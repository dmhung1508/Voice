"""Anonymous speaker turns and cross-call matching for the API integration."""

from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
from transcribe import load_audio
from transformers import AutoModelForAudioFrameClassification, AutoProcessor


class NemotronDiarizer:
    def __init__(self, model_dir: Path, device: str = "cpu"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False
        )
        self.model = (
            AutoModelForAudioFrameClassification.from_pretrained(
                model_dir,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                use_kernels=False,
            )
            .eval()
            .to(device)
        )

    def diarize(self, samples):
        inputs = self.processor(samples, sampling_rate=16000).to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        rows = self.processor.extract_speaker_dict(logits, inputs.get("attention_mask"))[0]
        labels, segments = {}, []
        for row in sorted(rows, key=lambda item: (float(item["Start"]), int(item["Speaker"]))):
            start = max(0.0, float(row["Start"]))
            end = min(len(samples) / 16000, float(row["End"]))
            if start < end:
                slot = int(row["Speaker"])
                label = labels.setdefault(slot, chr(ord("A") + len(labels)))
                segments.append({"start_seconds": start, "end_seconds": end, "speaker": label})
        return segments


def transcribe_with_speakers(audio_path, transcriber, diarizer):
    samples = load_audio(audio_path)
    result = transcriber.transcribe_samples(samples, timestamps=True)
    segments = diarizer.diarize(samples)
    words = []
    for item in result["alignment"]["chunks"]:
        start, end = item["timestamp"]
        if start is None or end is None:
            continue
        start, end = max(0, start), min(result["duration_seconds"], end)
        speaker, status = word_speaker(start, end, segments)
        words.append(
            {
                "text": item["text"],
                "start_seconds": start,
                "end_seconds": end,
                "speaker": speaker,
                "status": status,
            }
        )
    return {**result, "speaker_segments": segments, "speaker_turns": group_words(words)}


def match_recordings(recordings, extractor):
    """recordings maps unique call IDs to (16 kHz samples, Nemotron segments)."""
    groups, vectors = {}, {}
    for call, (samples, segments) in recordings.items():
        for speaker in sorted({segment["speaker"] for segment in segments}):
            key = (call, speaker)
            regions = exclusive_regions(segments, speaker)
            windows = disjoint_windows(samples, regions)
            groups[key] = {
                "audio_id": call,
                "speaker": speaker,
                "exclusive_seconds": round(sum(end - start for start, end in regions), 2),
                "disjoint_windows": len(windows),
            }
            embeddings = np.asarray([extractor(window) for window in windows])
            if len(embeddings) >= 2:
                center = embeddings.mean(axis=0)
                norm = np.linalg.norm(center)
                if norm > 1e-9:
                    vectors[key] = embeddings, center / norm
    pairs = []
    for a, b in combinations(vectors, 2):
        x, center_x = vectors[a]
        y, center_y = vectors[b]
        similarity = x @ y.T
        pairs.append(
            {
                "groups": [a, b],
                "centroid_cosine": float(center_x @ center_y),
                "window_median_cosine": float(np.median(similarity)),
                "window_q25_cosine": float(np.percentile(similarity, 25)),
            }
        )
    return cluster_calls({"groups": groups, "pairs": pairs, "model": "CAM++ CN/EN 3D-Speaker"})


class Embeddings:
    def __init__(self, model_path: Path):
        import kaldi_native_fbank as knf
        import onnxruntime as ort

        self.knf = knf
        self.opts = knf.FbankOptions()
        self.opts.frame_opts.dither = 0
        self.opts.frame_opts.snip_edges = True
        self.opts.frame_opts.samp_freq = 16000
        self.opts.frame_opts.frame_length_ms = 25
        self.opts.frame_opts.frame_shift_ms = 10
        self.opts.frame_opts.window_type = "povey"
        self.opts.mel_opts.num_bins = 80
        self.opts.mel_opts.low_freq = 20
        self.opts.mel_opts.high_freq = 0
        self.opts.energy_floor = 1
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.path = Path(model_path)
        self.session = ort.InferenceSession(
            str(self.path), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, audio):
        if len(audio) < 12000:
            return None
        fb = self.knf.OnlineFbank(self.opts)
        fb.accept_waveform(16000, audio.astype(np.float32) * 32768)
        fb.input_finished()
        features = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(
            np.float32
        )
        features -= features.mean(axis=0, keepdims=True)
        result = self.session.run(["embs"], {"feats": features[None]})[0][0]
        return result / max(np.linalg.norm(result), 1e-9)


def word_speaker(start, end, segments):
    duration = end - start
    if duration <= 0:
        return None, "unknown"
    intersections = [
        (max(start, turn["start_seconds"]), min(end, turn["end_seconds"]), turn["speaker"])
        for turn in segments
        if turn["start_seconds"] < end and turn["end_seconds"] > start
    ]
    cuts = sorted({start, end, *(t for a, b, _ in intersections for t in (a, b))})
    exclusive, overlap = Counter(), 0.0
    for a, b in zip(cuts, cuts[1:]):
        active = {speaker for first, last, speaker in intersections if first < b and last > a}
        if len(active) > 1:
            overlap += b - a
        elif active:
            exclusive[next(iter(active))] += b - a
    if overlap / duration >= 0.20:
        return None, "overlap"
    if exclusive:
        (name, best), *others = exclusive.most_common()
        runner_up = others[0][1] if others else 0.0
        if best / duration >= 0.55 and runner_up / duration < 0.20:
            return name, "assigned"
    return None, "unknown"


def group_words(words):
    groups = []
    for word in words:
        previous = groups[-1] if groups else None
        if (
            previous
            and previous["speaker"] == word["speaker"]
            and previous["status"] == word["status"]
            and word["start_seconds"] - previous["end_seconds"] <= 0.75
        ):
            previous["end_seconds"] = max(previous["end_seconds"], word["end_seconds"])
            previous["text"] += " " + word["text"]
        else:
            groups.append(word.copy())
    return groups


def exclusive_regions(segments, speaker):
    cuts = sorted({turn[key] for turn in segments for key in ("start_seconds", "end_seconds")})
    regions = []
    for start, end in zip(cuts, cuts[1:]):
        active = {
            turn["speaker"]
            for turn in segments
            if turn["start_seconds"] < end and turn["end_seconds"] > start
        }
        if active != {speaker}:
            continue
        if regions and regions[-1][1] == start:
            regions[-1] = (regions[-1][0], end)
        else:
            regions.append((start, end))
    return [(a + 0.04, b - 0.04) for a, b in regions if b - a >= 0.28]


def disjoint_windows(samples, regions):
    sample_rate, width = 16000, 44800
    pieces = [samples[round(a * sample_rate) : round(b * sample_rate)] for a, b in regions]
    if not pieces:
        return []
    single_voice = np.concatenate(pieces)
    full, remaining = divmod(len(single_voice), width)
    return [single_voice[i : i + width] for i in range(0, full * width, width)] + (
        [single_voice[full * width :]] if remaining >= 24000 else []
    )


MIN_CENTROID = 0.66
MIN_MEDIAN = 0.50
MIN_Q25 = 0.40
MIN_MARGIN = 0.08


def cluster_calls(evidence):
    groups = evidence["groups"]
    pairs = {frozenset(pair["groups"]): pair for pair in evidence["pairs"]}

    def same_file(a, b):
        return groups[a]["audio_id"] == groups[b]["audio_id"]

    def margin(a, b, score):
        rivals = [
            pairs[frozenset((a, candidate))]["centroid_cosine"]
            for candidate in groups
            if candidate != b and same_file(b, candidate) and frozenset((a, candidate)) in pairs
        ]
        return score - max(rivals) if rivals else None

    accepted = {}
    for pair in evidence["pairs"]:
        a, b = pair["groups"]
        score = pair["centroid_cosine"]
        if same_file(a, b):
            continue
        alternatives = [margin(a, b, score), margin(b, a, score)]
        if (
            score >= MIN_CENTROID
            and pair["window_median_cosine"] >= MIN_MEDIAN
            and pair["window_q25_cosine"] >= MIN_Q25
            and all(value is not None and value >= MIN_MARGIN for value in alternatives)
        ):
            accepted[frozenset((a, b))] = {**pair, "margins": alternatives}

    clusters = [[key] for key in groups]
    # Each merged group must pass the evidence checks for every cross-file pair.
    while True:
        options = []
        for i, j in combinations(range(len(clusters)), 2):
            edges = [accepted.get(frozenset((a, b))) for a, b in product(clusters[i], clusters[j])]
            if all(edges):
                options.append((min(edge["centroid_cosine"] for edge in edges), i, j))
        if not options:
            break
        _, i, j = max(options)
        clusters[i].extend(clusters.pop(j))

    matches = []
    for index, members in enumerate(
        sorted((sorted(c) for c in clusters if len(c) > 1), key=lambda c: (-len(c), c)), 1
    ):
        assert len(members) == len({groups[key]["audio_id"] for key in members})
        matches.append(
            {
                "id": f"G{index:02}",
                "members": [groups[key] for key in members],
                "pairs": [accepted[frozenset(pair)] for pair in combinations(members, 2)],
            }
        )
    output = {
        "model": evidence["model"],
        "identity_confirmed": False,
        "reference_used": False,
        "scope": "tentative clusters, only high-scoring complete-link matches",
        "thresholds": {
            "centroid": MIN_CENTROID,
            "window_median": MIN_MEDIAN,
            "window_q25": MIN_Q25,
            "mutual_margin": MIN_MARGIN,
        },
        "clusters": matches,
        "unmatched": [groups[cluster[0]] for cluster in clusters if len(cluster) == 1],
    }
    return output
