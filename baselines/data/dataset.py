import copy
from collections.abc import Iterator
from typing import NamedTuple

import pandas as pd
import torch

import pseval
from baselines.data import codec as codec_lib
from baselines.data import features
from pseval import data


class Events(NamedTuple):
    """The events of a batch of sequences, as the model reads them, PAD (row 0, or 0.0) past
    each sequence.

    Encoded events not yet gathered into sequences are one flat sequence `[E]` per field.
    """

    activities: torch.Tensor  # int64, [B, T]
    resources: torch.Tensor  # int64, [B, T]
    inter_event_times: torch.Tensor  # float32, standardized input encoding, [B, T]
    categorical_attributes: torch.Tensor  # int64, [B, T, C]
    numeric_attributes: torch.Tensor  # float32, standardized, [B, T, N]
    # float32 0/1, 0.0 where the log had no value, [B, T, N]
    numeric_attributes_present: torch.Tensor
    length: torch.Tensor  # int64, the unpadded length of each sequence, [B]

    def pad_mask(self) -> torch.Tensor:
        """`[B, T]`, True where a position holds padding."""
        positions = torch.arange(end=self.activities.size(dim=-1), device=self.length.device)
        return positions.unsqueeze(dim=0) >= self.length.unsqueeze(dim=1)

    def rows(self, index: slice | torch.Tensor) -> 'Events':
        """Select sequences, every field along its first dimension."""
        return Events(*(field[index] for field in self))

    def repeat_rows(self, repeats: int) -> 'Events':
        """Repeat each sequence `repeats` times, the copies of a sequence adjacent."""
        return Events(*(field.repeat_interleave(repeats, dim=0) for field in self))

    def to(self, device: torch.device) -> 'Events':
        """Move every field to `device`."""
        return Events(*(field.to(device) for field in self))

    def gather(self, *, starts: torch.Tensor, lengths: torch.Tensor, width: int) -> 'Events':
        """Gather sequences of consecutive rows from flat events.

        Args:
            starts: `[B]` the flat row each sequence starts at.
            lengths: `[B]` the events of each sequence.
            width: The padded width, at least the longest sequence.

        Returns:
            The sequences, `[B, width]` per field.
        """
        rows, is_event = _padded_rows(starts=starts, lengths=lengths, width=width)
        return Events(
            *(_gather_padded(channel, rows=rows, is_event=is_event) for channel in self[:-1]),
            length=lengths,
        )


class PrefixSuffixBatch(NamedTuple):
    """A batch of prefixes and the observed suffix following each, with the decoder's time target
    aligned to the suffix positions it is read at."""

    prefix: Events  # the condition: the events of the prefix, no EOT
    suffix: Events  # what the decoder must produce: content, EOT, then padding
    # Standardized minutes until the event at each suffix position, in the target encoding.
    inter_event_times: torch.Tensor  # float32, [B, T], 0.0 from the EOT on

    def timed_positions(self) -> torch.Tensor:
        """`[B, T]`, True at real suffix events, excluding the terminal EOT and padding."""
        positions = torch.arange(
            end=self.suffix.activities.size(dim=1), device=self.suffix.length.device
        )
        return positions.unsqueeze(dim=0) < (self.suffix.length - 1).unsqueeze(dim=1)

    def to(self, device: torch.device) -> 'PrefixSuffixBatch':
        """Move every tensor field to `device`."""
        return PrefixSuffixBatch(
            prefix=self.prefix.to(device),
            suffix=self.suffix.to(device),
            inter_event_times=self.inter_event_times.to(device),
        )


def encode_events(codec: codec_lib.Codec, events: pd.DataFrame) -> Events:
    """Encode events, their derived features included, as one flat sequence `[E]` of every row."""
    numeric_attributes, numeric_attributes_present = codec.encode_numeric_features(events)
    return Events(
        # Pandas can expose a read-only view, so the integer channels are copied.
        activities=torch.tensor(data=codec.activity.encode(events[data.ACTIVITY_KEY])),
        resources=torch.tensor(data=codec.resource.encode(events)),
        inter_event_times=torch.from_numpy(codec.input_inter_event_time.encode(events)),
        categorical_attributes=torch.from_numpy(codec.encode_categorical_features(events)),
        numeric_attributes=torch.from_numpy(numeric_attributes),
        numeric_attributes_present=torch.from_numpy(numeric_attributes_present),
        length=torch.tensor(data=len(events), dtype=torch.long),
    )


def encode_prefixes(codec: codec_lib.Codec, prefixes: pseval.PrefixBatch) -> Events:
    """Encode a batch of observed prefixes, padded to the longest of them.

    Returns:
        The prefixes, `[N, P]` per field. Nothing past a prefix's last event is read.
    """
    events = encode_events(codec, features.derive_features(prefixes.events, prefixes.offsets))
    offsets = torch.from_numpy(prefixes.offsets)
    lengths = offsets.diff()
    return events.gather(starts=offsets[:-1], lengths=lengths, width=int(lengths.max()))


class PrefixSuffixDataset:
    """Every prefix of a split paired with its observed suffix, read a batch of pairs at a time.

    A prefix of `length` events is `events[:length]` of its case and its suffix is
    `events[length:]` followed by EOT, each padded to the longest of its batch.
    """

    def __init__(self, log: pseval.Log, codec: codec_lib.Codec) -> None:
        """Encode the split whole and enumerate its prefixes.

        Args:
            log: A benchmark split.
            codec: The codec fitted on the train split.
        """
        self.eot_index = codec.activity.eot_index
        offsets = log.case_offsets
        events = features.derive_features(log.events, offsets)
        self._events = encode_events(codec, events)
        self._target = torch.from_numpy(codec.inter_event_time.encode(events))
        case, prefix_lengths = log.prefix_positions()
        # [N] The first row of every prefix's case, the prefix length, and the suffix length.
        self._starts = torch.from_numpy(offsets[case])
        self._prefix_lengths = torch.from_numpy(prefix_lengths)
        self._suffix_lengths = torch.from_numpy(offsets[case + 1]) - (
            self._starts + self._prefix_lengths
        )

    def __len__(self) -> int:
        return len(self._starts)

    def subset(self, *, size: int, generator: torch.Generator) -> 'PrefixSuffixDataset':
        """A random `size` of the pairs drawn once, or every pair if there are no more.

        Every validation of a run then reads the same pairs, so two of its points differ because
        the model moved rather than because the sample did.
        """
        if len(self) <= size:
            return self
        index = torch.randperm(n=len(self), generator=generator)[:size]
        subset = copy.copy(self)
        subset._starts = self._starts[index]
        subset._prefix_lengths = self._prefix_lengths[index]
        subset._suffix_lengths = self._suffix_lengths[index]
        return subset

    def batches(
        self, *, batch_size: int, generator: torch.Generator | None = None
    ) -> Iterator[PrefixSuffixBatch]:
        """Every pair once, `batch_size` at a time, shuffled under `generator` and in order
        without it."""
        order = (
            torch.randperm(n=len(self), generator=generator)
            if generator is not None
            else torch.arange(end=len(self))
        )
        for index in order.split(batch_size):
            yield self._batch(index)

    def _batch(self, index: torch.Tensor) -> PrefixSuffixBatch:
        """The pairs at `index` `[B]`, prefixes and suffixes each padded to the longest of them."""
        starts = self._starts[index]
        prefix_lengths = self._prefix_lengths[index]
        suffix_lengths = self._suffix_lengths[index]
        suffix_starts = starts + prefix_lengths
        prefix = self._events.gather(
            starts=starts, lengths=prefix_lengths, width=int(prefix_lengths.max())
        )
        # One position more than the longest suffix, for its EOT.
        width = int(suffix_lengths.max()) + 1
        suffix = self._events.gather(starts=suffix_starts, lengths=suffix_lengths, width=width)
        rows, is_event = _padded_rows(starts=suffix_starts, lengths=suffix_lengths, width=width)
        return PrefixSuffixBatch(
            prefix=prefix,
            suffix=suffix._replace(
                activities=suffix.activities.scatter(
                    dim=1, index=suffix_lengths.unsqueeze(dim=1), value=self.eot_index
                ),
                length=suffix_lengths + 1,
            ),
            inter_event_times=_gather_padded(self._target, rows=rows, is_event=is_event),
        )


def _padded_rows(
    *, starts: torch.Tensor, lengths: torch.Tensor, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`[B, width]` flat rows of each sequence's positions, row 0 past its end, and whether each
    position holds an event."""
    positions = torch.arange(end=width)
    is_event = positions.unsqueeze(dim=0) < lengths.unsqueeze(dim=1)  # [B, width]
    rows = (starts.unsqueeze(dim=1) + positions).masked_fill(mask=~is_event, value=0)
    return rows, is_event


def _gather_padded(
    channel: torch.Tensor, *, rows: torch.Tensor, is_event: torch.Tensor
) -> torch.Tensor:
    """Read a flat channel `[E, ...]` at `rows` `[B, W]`, zero where not `is_event`:
    `[B, W, ...]`."""
    gathered = channel[rows]
    padding = ~is_event.view(*is_event.shape, *[1] * (gathered.dim() - 2))
    return gathered.masked_fill(mask=padding, value=0)
