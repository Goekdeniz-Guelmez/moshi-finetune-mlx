import json
import math
import os
from collections import deque
from dataclasses import dataclass
from functools import reduce

import mlx.core as mx
import numpy as np
import sentencepiece

try:
    from moshi_mlx.conditioners import ConditionAttributes
except ImportError:
    ConditionAttributes = None  # type: ignore

Alignment = tuple[str, tuple[float, float], str]
TokenizedAlignment = tuple[list[int], tuple[float, float], str]


@dataclass
class Sample:
    codes: mx.array
    condition_attributes: object | None = None  # ConditionAttributes or dict


@dataclass
class Batch:
    codes: mx.array
    condition_attributes: list | None = None

    @classmethod
    def collate(cls, batch: list["Sample"]) -> "Batch":
        codes = mx.concatenate([b.codes for b in batch], axis=0)
        if batch[0].condition_attributes is None:
            return Batch(codes)
        return Batch(codes, [b.condition_attributes for b in batch])


def tokenize(
    tokenizer: sentencepiece.SentencePieceProcessor,
    text: str,
    bos: bool = True,
    alpha: float | None = None,
):
    """Tokenize the given string, accounting for new lines, optionally adding BOS."""
    nl_piece = tokenizer.encode("\n")[-1]
    if alpha is not None:
        tokens = tokenizer.encode(
            text.split("\n"), enable_sampling=True, alpha=alpha, nbest_size=-1
        )
    else:
        tokens = tokenizer.encode(text.split("\n"))
    tokens = reduce(lambda a, b: [*a, nl_piece, *b], tokens)
    if bos:
        tokens = [tokenizer.bos_id(), *tokens]
    return tokens


class Interleaver:
    """Interleaver with basic features.

    Args:
        tokenizer: text tokenizer used by the model.
        audio_frame_rate: frame rate of the audio tokenizer.
        text_padding: special token used for text padding.
        end_of_text_padding: special token used to indicate end of text padding.
        zero_padding: special token id indicating that a 0 should be used instead of an embedding.
        in_word_padding: padding used within a word segment. Defaults to text_padding.
        keep_main_only: if True, only keep alignments with the main speaker.
        keep_and_shift: if True, do not drop any alignment except those with negative duration.
        use_bos_eos: if True, insert BOS/EOS for speaker turns.
        audio_delay: delay between text and audio (positive = text leads audio).
        proba: probability of keeping the text.
    """

    def __init__(
        self,
        tokenizer: sentencepiece.SentencePieceProcessor,
        audio_frame_rate: float,
        text_padding: int,
        end_of_text_padding: int,
        zero_padding: int,
        in_word_padding: int | None = None,
        keep_main_only: bool = False,
        main_speaker_label: str = "SPEAKER_MAIN",
        use_bos_eos: bool = False,
        keep_and_shift: bool = False,
        audio_delay: float = 0.0,
        proba: float = 1.0,
    ):
        self.tokenizer = tokenizer
        self.audio_frame_rate = audio_frame_rate
        self.text_padding = text_padding
        self.end_of_text_padding = end_of_text_padding
        self.zero_padding = zero_padding
        self.in_word_padding = (
            self.text_padding if in_word_padding is None else in_word_padding
        )
        self.keep_main_only = keep_main_only
        self.main_speaker_label = main_speaker_label
        self.use_bos_eos = use_bos_eos
        self.keep_and_shift = keep_and_shift
        self.audio_delay = audio_delay
        self.proba = proba

    @property
    def special_tokens(self) -> set[int]:
        return {
            self.text_padding,
            self.end_of_text_padding,
            self.tokenizer.bos_id(),
            self.tokenizer.eos_id(),
            self.zero_padding,
            self.in_word_padding,
        }

    def _tokenize(self, alignments: list[Alignment]) -> list[TokenizedAlignment]:
        out = []
        for word, ts, speaker in alignments:
            toks = tokenize(self.tokenizer, word.strip(), bos=False)
            out.append((toks, ts, speaker))
        return out

    def _keep_main_only(
        self, alignments: list[TokenizedAlignment], main_speaker: str
    ) -> list[TokenizedAlignment]:
        return [a for a in alignments if a[2] == main_speaker]

    def _keep_those_with_duration(
        self, alignments: list[TokenizedAlignment]
    ) -> list[TokenizedAlignment]:
        return [a for a in alignments if a[1][0] < a[1][1]]

    def _add_delay(
        self, alignments: list[TokenizedAlignment]
    ) -> list[TokenizedAlignment]:
        return [
            (a[0], (a[1][0] - self.audio_delay, a[1][1] - self.audio_delay), a[2])
            for a in alignments
            if a[1][1] > self.audio_delay
        ]

    def _insert_bos_eos(
        self, alignments: list[TokenizedAlignment], main_speaker: str
    ) -> list[TokenizedAlignment]:
        out: list[TokenizedAlignment] = []
        last_speaker = None
        for toks, ts, speaker in alignments:
            toks = list(toks)
            if speaker == last_speaker:
                pass
            elif speaker == main_speaker:
                toks.insert(0, self.tokenizer.bos_id())
            elif last_speaker == main_speaker:
                assert out
                toks.insert(0, self.tokenizer.eos_id())
            last_speaker = speaker
            out.append((toks, ts, speaker))
        return out

    def build_token_stream(
        self,
        alignments: list[TokenizedAlignment] | None,
        segment_duration: float,
    ) -> mx.array:
        """Build the token stream from tokenized alignments."""
        T = math.ceil(segment_duration * self.audio_frame_rate)
        if alignments is None:
            text_tokens = [self.zero_padding] * T
        else:
            text_tokens = [self.text_padding] * T
            i = 0
            to_append_stack: deque = deque()
            last_word_end = -1
            for t in range(T):
                while (
                    i < len(alignments)
                    and alignments[i][1][0] * self.audio_frame_rate < t + 1
                ):
                    tokenized = alignments[i][0]
                    last_word_end = int(alignments[i][1][1] * self.audio_frame_rate)
                    if self.keep_and_shift:
                        to_append_stack.extend(tokenized)
                    else:
                        to_append_stack = deque(tokenized)
                    i += 1
                if to_append_stack:
                    if t > 0 and text_tokens[t - 1] in [
                        self.text_padding,
                        self.in_word_padding,
                    ]:
                        text_tokens[t - 1] = self.end_of_text_padding
                    next_token = to_append_stack.popleft()
                    text_tokens[t] = next_token
                elif t <= last_word_end:
                    text_tokens[t] = self.in_word_padding

        if self.audio_delay < 0:
            prefix_length = int(self.audio_frame_rate * -self.audio_delay)
            text_tokens[:prefix_length] = [self.zero_padding] * prefix_length

        return mx.array(text_tokens, dtype=mx.int32).reshape(1, 1, -1)

    def prepare_item(
        self,
        alignments: list[Alignment] | None,
        segment_duration: float,
        main_speaker: str | None = None,
    ) -> mx.array:
        """Process alignments and call build_token_stream."""
        if alignments is None:
            tokenized = None
        else:
            tokenized = self._tokenize(sorted(alignments, key=lambda x: x[1][0]))
            if self.keep_main_only:
                main_speaker = main_speaker or self.main_speaker_label
                tokenized = self._keep_main_only(tokenized, main_speaker)
            elif self.use_bos_eos:
                main_speaker = main_speaker or self.main_speaker_label
                tokenized = self._insert_bos_eos(tokenized, main_speaker)
            tokenized = self._keep_those_with_duration(tokenized)
            if self.audio_delay != 0:
                tokenized = self._add_delay(tokenized)
        return self.build_token_stream(tokenized, segment_duration)


def dicho(alignment, val, i=0, j=None):
    if j is None:
        j = len(alignment)
    if i == j:
        return i
    k = (i + j) // 2
    if alignment[k][1][0] < val:
        return dicho(alignment, val, k + 1, j)
    else:
        return dicho(alignment, val, i, k)


class InterleavedTokenizer:
    def __init__(self, mimi, interleaver: Interleaver, duration_sec: float):
        self.mimi = mimi
        self.interleaver = interleaver
        self.duration_sec = duration_sec
        self.num_audio_frames = math.ceil(duration_sec * mimi.frame_rate)

    def __call__(self, wav: np.ndarray, start_sec: float, path: str) -> Sample:
        # Encode audio with Mimi (frozen codec)
        audio_array = mx.array(wav)
        audio_tokens = self.mimi.encode(audio_array[:, None])
        audio_tokens = audio_tokens[..., : self.num_audio_frames]
        this_num_audio_frames = audio_tokens.shape[-1]

        # Pad audio tokens to fixed length
        pad_amount = self.num_audio_frames - this_num_audio_frames
        if pad_amount > 0:
            pad_val = self.interleaver.zero_padding
            audio_tokens = mx.pad(
                audio_tokens,
                [(0, 0)] * (audio_tokens.ndim - 1) + [(0, pad_amount)],
                constant_values=pad_val,
            )
        audio_tokens = audio_tokens.reshape(1, -1, self.num_audio_frames)

        # Load transcript alignment
        info_file = os.path.splitext(path)[0] + ".json"
        with open(info_file) as f:
            data = json.load(f)
        alignments = data["alignments"]

        start_alignment = dicho(alignments, start_sec)
        end_alignment = dicho(alignments, start_sec + self.duration_sec)
        alignments = [
            (a[0], (a[1][0] - start_sec, a[1][1] - start_sec), a[2])
            for a in alignments[start_alignment:end_alignment]
        ]

        text_tokens = self.interleaver.prepare_item(alignments, this_num_audio_frames)

        # Pad text tokens to fixed length
        text_pad = self.num_audio_frames - text_tokens.shape[-1]
        if text_pad > 0:
            text_tokens = mx.pad(
                text_tokens,
                [(0, 0)] * (text_tokens.ndim - 1) + [(0, text_pad)],
                constant_values=self.interleaver.zero_padding,
            )

        codes = mx.concatenate([text_tokens, audio_tokens], axis=1)
        return Sample(codes, data.get("text_conditions", None))
