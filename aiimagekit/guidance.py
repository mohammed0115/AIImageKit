"""The plain-language guidance block of every top-level result, and its one wording table.

Every result a caller gets back as a whole (``VisualContext``, ``DatasetIndex``,
``DatasetQA``, ``ImageRecords``) carries a ``Guidance(summary, caveats, next_steps)``
block: what the result says, what to watch for, and what to do next. The shape is the
same as the guidance block of the sister tabular library, so an agent can read both the
same way; this module does not import it (or anything else from this library).

All the words come from ``WORDING``, one table keyed by the stable codes the library
emits:

* ``finding``: the finding codes of a single-image ``VisualContext`` (``quality.*``,
  ``geometry.*``, ``color.*``, ``input.*``);
* ``caveat``: the dataset-level caveat codes (``dataset.*``, ``qa.*``, ``records.*``);
* ``advice``: next steps that do not belong to one caveat (``<family>.advice.*``);
* ``summary``: the one-line summary of each result (``<family>.summary``).

Texts are ``str.format`` templates; the code that emits a caveat passes its numbers. A
code missing from the table raises ``KeyError`` (a test fails on any emitted code without
wording). What it does not do: compute anything, read data or decide anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "GUIDANCE_JSON_SCHEMA",
    "KINDS",
    "WORDING",
    "Guidance",
    "Wording",
    "build_guidance",
    "caveat_text",
    "codes_of_kind",
    "meaning",
    "next_step_text",
    "summary_text",
    "validate_guidance",
]

#: Kinds of entry in ``WORDING``.
KINDS: tuple[str, ...] = ("finding", "caveat", "advice", "summary")


@dataclass(frozen=True, slots=True)
class Guidance:
    """What a result means, what to watch for, and what to do next.

    ``summary``: one or two plain sentences with the measured numbers. ``caveats``: risks
    and assumptions that apply to this result; empty when none of the known risky cases
    was detected, which is not a guarantee that the result is sound. ``next_steps``:
    concrete actions, most important first.
    """

    summary: str
    caveats: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe mapping of the block."""
        return {
            "summary": self.summary,
            "caveats": list(self.caveats),
            "next_steps": list(self.next_steps),
        }


def build_guidance(
    summary: str,
    caveats: Iterable[str | None] = (),
    next_steps: Iterable[str | None] = (),
) -> Guidance:
    """A ``Guidance`` without empty entries and without repeats (first-seen order kept)."""
    return Guidance(
        summary=summary,
        caveats=tuple(dict.fromkeys(t for t in caveats if t)),
        next_steps=tuple(dict.fromkeys(t for t in next_steps if t)),
    )


@dataclass(frozen=True, slots=True)
class Wording:
    """The words of one code.

    ``meaning``: what the code means, in a fixed sentence (catalogues, the capability
    descriptor). ``text``: the caveat (or summary) template shown in a result; ``None``
    for advice. ``next_step``: the action template, or ``None``. ``parts``: optional
    fragments the emitting code adds to ``text`` when a condition holds.
    """

    kind: str
    meaning: str
    text: str | None = None
    next_step: str | None = None
    parts: Mapping[str, str] = field(default_factory=dict)


def _f(meaning: str, text: str, next_step: str | None = None) -> Wording:
    return Wording("finding", meaning, text, next_step)


def _c(
    meaning: str,
    text: str,
    next_step: str | None = None,
    parts: Mapping[str, str] | None = None,
) -> Wording:
    return Wording("caveat", meaning, text, next_step, dict(parts or {}))


def _a(meaning: str, next_step: str) -> Wording:
    return Wording("advice", meaning, None, next_step)


def _s(meaning: str, text: str) -> Wording:
    return Wording("summary", meaning, text)


# Steps shared by several codes: one string each, referenced from every code it serves.
_STRIP = (
    "Before sharing the file, write a copy without metadata (aiimagekit.save_clean or "
    "strip_metadata)."
)
_QA_LIMIT = "Raise the limit that was reached (IndexLimits / QALimits) and re-run."
_QA_DUPLICATES = (
    "Look at the clusters (DatasetQA.clusters()): keep one image per cluster if the copies "
    "add nothing; near-duplicate clusters are candidates, not proof."
)
_QA_BALANCE = (
    "Split with stratification by label, report per-label metrics, and collect more images "
    "for the smallest labels (or weight them)."
)
_QA_SHORTCUT = (
    "Make the labels look alike apart from their content: resize to one size, convert to one "
    "format, and check that quality does not depend on the label."
)
_QUALITY_SHORTCUT = (
    "The {check} check fails for {high_share:.0%} of {high_label} but {low_share:.0%} of "
    "{low_label}: image quality can become a shortcut a model learns instead of the content."
)


def _quality_differs(check: str) -> Wording:
    return _c(
        f"the share of images failing the {check} check differs by label by 25 points or more",
        _QUALITY_SHORTCUT.replace("{check}", check),
        _QA_SHORTCUT,
    )


#: Every code the library emits (and its advice and summaries), with its words.
WORDING: dict[str, Wording] = {
    # ---- single-image findings (VisualContext) -----------------------------------------
    "quality.blur": _f(
        "image is blurred (re-blur score above limit)",
        "The image is blurred ({message}): edges, fine detail and any size or colour "
        "measured on them are unreliable.",
        "Retake the photo with the camera steady and in focus; if only part of the image "
        "matters, measure blur there (AnalysisConfig.blur_region).",
    ),
    "quality.motion_blur": _f(
        "blur is strongly directional: camera or subject moved",
        "The blur is directional ({message}): the camera or the subject moved during the exposure.",
        "Hold the camera still (or use a shorter exposure) and retake the photo.",
    ),
    "quality.underexposed": _f(
        "image too dark or shadows crushed",
        "The image is too dark ({message}): detail in the shadows is lost and colours there "
        "are not reliable.",
        "Add light or raise the exposure and retake; brightening afterwards does not bring "
        "back clipped shadows.",
    ),
    "quality.overexposed": _f(
        "image too bright or highlights clipped",
        "The image is too bright ({message}): clipped highlights hold no detail and no "
        "measurable colour.",
        "Lower the exposure or soften the light and retake.",
    ),
    "quality.glare": _f(
        "specular highlights (glare) cover more than the allowed area",
        "Glare covers too much of the image ({message}): the surface under it cannot be "
        "seen or measured.",
        "Change the angle of the camera or the light (or use diffuse light) and retake; if "
        "only part of the image matters, limit the check to it (AnalysisConfig.glare_region).",
    ),
    "quality.noise": _f(
        "noise level above limit",
        "The image is noisy ({message}): fine texture and small colour differences are not "
        "reliable.",
        "Use more light (a lower ISO) and retake; noise is a warning, not a failure, on its own.",
    ),
    "geometry.no_markers": _f(
        "a marker layout was given but too few markers were found",
        "Too few markers were found ({message}): the plane, its scale and any chart on it "
        "were not measured.",
        "Retake with every marker fully visible, sharp and not covered by glare, or check "
        "that the marker layout and dictionary match the printed markers.",
    ),
    "geometry.pose_extrapolated": _f(
        "plane pose rests on few markers: far regions are extrapolated",
        "The plane pose rests on few markers ({message}): positions far from them are "
        "extrapolated and less accurate.",
        "Keep more markers in view (three or more) when positions far from them matter.",
    ),
    "geometry.pose_inconsistent": _f(
        "the plane pose disagrees with many detected marker corners (fewer than half are "
        "inliers, or the RMS error over all corners exceeds the inlier threshold): lens "
        "distortion or bad detections; plane measurements are unreliable",
        "The plane pose does not fit the marker corners well ({message}): lens distortion "
        "or a wrong detection; sizes and positions on the plane are unreliable.",
        "Check that the board is flat and the markers are printed at the layout's size; "
        "retake from further away or with less wide-angle distortion.",
    ),
    "geometry.region_unmapped": _f(
        "a region was given in plane coordinates but no plane pose was found: it is not "
        "measured (its colour entry is null, glare / blur there are not measured)",
        "Some regions were given in plane units but no plane pose was found ({message}): "
        "they were not measured.",
        "Make the markers visible so the plane pose can be found, or give those regions in "
        "image pixels.",
    ),
    "geometry.no_quad": _f(
        "quadrilateral detection was requested but none was found",
        "No dominant four-sided outline was found ({message}).",
        "Retake with the whole flat object in view against a contrasting background.",
    ),
    "color.not_calibrated": _f(
        "a chart was given but could not be measured",
        "The colour chart could not be measured ({message}): colours are not chart-corrected.",
        "Retake with the chart fully visible, evenly lit and without glare.",
    ),
    "color.calibration_failed": _f(
        "chart Delta-E after correction exceeds the limit",
        "The colour correction from the chart is not accurate enough ({message}): absolute "
        "colour values are not reliable.",
        "Check the chart's reference values and the light (one light source, no colour "
        "cast from nearby surfaces), then retake.",
    ),
    "color.white_reference_failed": _f(
        "white reference shows a cast, bad exposure or uneven light",
        "The white reference is not neutral, well exposed or evenly lit ({message}): colours "
        "judged against it can be off.",
        "Light the white reference evenly, keep it out of shadow and glare, and retake.",
    ),
    "color.white_balance_unreliable": _f(
        "chart-free white balance was not applied or is flagged: the scene does not fit the "
        "estimation method, or the neutral reference is clipped or not uniform",
        "The chart-free white balance is not reliable here ({message}).",
        "Put a neutral surface (white or grey paper) in the photo and pass it as "
        "WhiteBalanceSettings.reference_region.",
    ),
    "color.cast_estimated": _f(
        "chart-free estimate of a colour cast in the light (relative, not a colorimetric value)",
        "The light seems to have a colour cast ({message}); this is a relative estimate, not "
        "a calibrated colour value.",
        None,
    ),
    "input.warning": _f(
        "something was changed or assumed while loading the image",
        "Loading the image changed or assumed something ({message}).",
        None,
    ),
    "input.identifying_metadata": _f(
        "the file carries metadata that can identify a person, place or device (e.g. GPS); "
        "only the kinds are reported, never the values",
        "The file carries identifying metadata ({message}); only the kinds were read, never "
        "the values.",
        _STRIP,
    ),
    "visual_context.advice.not_measured": _a(
        "a requested check could not be measured",
        "Some check could not be measured (verdict not_measured): read the section verdicts "
        "before relying on the result.",
    ),
    "visual_context.summary": _s(
        "one line about a single-image result",
        "Verdict {verdict}: {errors} error, {warnings} warning and {infos} info finding(s).",
    ),
    # ---- dataset index (DatasetIndex) ---------------------------------------------------
    "dataset.empty": _c(
        "no image file was found under the root",
        "No image files were found under the root.",
    ),
    "dataset.truncated": _c(
        "a walk or manifest limit stopped the index: it is incomplete",
        "A limit stopped the walk: the index is INCOMPLETE (see the walk.max_* / "
        "manifest.max_rows problems).",
        "Raise the limit in IndexLimits or index a smaller folder.",
    ),
    "dataset.problem_files": _c(
        "some indexed files cannot be used (empty, unreadable, unrecognised, too large ...)",
        "{count} file(s) cannot be used ({listed}).",
        "Fix or remove the files listed under problems with status not 'ok'.",
    ),
    "dataset.duplicate_files": _c(
        "some files have identical bytes (the same image_id)",
        "{ids} image_id(s) appear more than once ({files} files with identical bytes).",
        "Review index.duplicates(): keep one copy, or keep copies in the same split.",
    ),
    "dataset.duplicates_across_splits": _c(
        "identical files sit in more than one split",
        "{count} of them sit in more than one split: identical images in training and "
        "evaluation make scores look better than they are.",
    ),
    "dataset.duplicates_across_labels": _c(
        "identical files carry different labels",
        "{count} of them carry different labels: at least one label is wrong.",
    ),
    "dataset.unlabelled": _c(
        "usable images without a label in a labelled layout",
        "{count} usable image(s) have no label.",
    ),
    "dataset.single_label": _c(
        "only one label was found",
        "Only one label was found ({label!r}). If that folder only holds the images, index "
        "with labels='none'.",
    ),
    "dataset.few_images_per_label": _c(
        "some labels have fewer than 10 usable images",
        "Labels with fewer than {limit} usable images: {listed}.",
    ),
    "dataset.label_imbalance": _c(
        "the largest label has 10 times as many images as the smallest, or more",
        "The largest label has {ratio:.0f}x as many images as the smallest ({high} vs {low}).",
    ),
    "dataset.similar_labels": _c(
        "labels that differ only in case or spaces",
        "Labels that differ only in case or spaces: {pairs}.",
    ),
    "dataset.mixed_formats": _c(
        "the usable files have more than one format",
        "Mixed file formats ({listed}): lossy JPEG next to lossless files can become a "
        "shortcut a model learns instead of the content.",
    ),
    "dataset.mixed_modes": _c(
        "the usable files have more than one pixel mode",
        "Mixed pixel modes ({listed}): convert to one mode (for example RGB) before training.",
    ),
    "dataset.advice.no_split": _a(
        "the index has no split",
        "No split was given: when you make one, keep identical images (same image_id) in the "
        "same split.",
    ),
    "dataset.advice.check": _a(
        "the index holds files; the deeper check is a separate step",
        "Exact duplicates are found here; to decode every image and find near-duplicates, "
        "leakage between splits and class balance, run check_dataset(index, root).",
    ),
    "dataset.summary": _s(
        "one line about a dataset index",
        "{files} image file(s) indexed ({layout} layout), {usable} usable, {labels} label(s), "
        "{caveats} caveat(s).",
    ),
    # ---- dataset check (DatasetQA) ------------------------------------------------------
    "qa.index_truncated": _c(
        "the index the check ran on was incomplete",
        "The index was INCOMPLETE (a walk limit was reached): so is this check.",
        _QA_LIMIT,
    ),
    "qa.max_images": _c(
        "QALimits.max_images reached: later images were not decoded (not_checked)",
        "QALimits.max_images reached: later images were not decoded (not_checked).",
        _QA_LIMIT,
    ),
    "qa.max_pair_checks": _c(
        "QALimits.max_pair_checks reached: the near-duplicate search stopped",
        "QALimits.max_pair_checks reached: the near-duplicate search stopped.",
        _QA_LIMIT,
    ),
    "qa.max_listed": _c(
        "QALimits.max_listed reached: not every leak or label conflict is listed",
        "QALimits.max_listed reached: not every leak or label conflict is listed.",
    ),
    "qa.no_images": _c(
        "the index has no usable image to check",
        "The index has no usable image to check.",
    ),
    "qa.decode_problems": _c(
        "images indexed as ok that cannot be used after decoding",
        "{count} image(s) indexed as ok cannot be used after decoding ({listed}).",
        "Re-export or remove the images whose status is not 'ok' (decode_failed, changed, "
        "...), then index again.",
    ),
    "qa.split_leakage": _c(
        "identical or near-identical images sit in more than one split",
        "{count} group(s) of identical or near-identical images sit in more than one split "
        "(links: {listed}): scores measured on the evaluation split look better than they "
        "are.",
        "Move each group listed under leaks into a single split (or re-split by group_id) "
        "and measure again: scores from the current split are optimistic.",
    ),
    "qa.label_conflicts": _c(
        "identical or near-identical images carry more than one label",
        "{count} cluster(s) of identical or near-identical images carry more than one label: "
        "at least one label is wrong, or the labels depend on something the pixels do not "
        "show.",
        "Review the clusters under label_conflicts: correct the wrong labels or remove the "
        "ambiguous images.",
    ),
    "qa.exact_duplicates": _c(
        "images stored in more than one file",
        "{count} image(s) are stored in more than one file (identical bytes).",
        _QA_DUPLICATES,
    ),
    "qa.near_duplicates": _c(
        "clusters of images whose perceptual hashes are close",
        "{clusters} cluster(s) join {images} distinct images whose perceptual hashes are "
        "within {threshold} bits (re-saved, resized or lightly edited copies, or very similar "
        "shots).",
        _QA_DUPLICATES,
    ),
    "qa.low_detail": _c(
        "nearly uniform images that the perceptual hash cannot compare",
        "{count} image(s) are nearly uniform: the perceptual hash cannot compare them, so "
        "only identical files are found among them.",
    ),
    "qa.few_images_per_label": _c(
        "some labels have fewer than 10 decoded images",
        "Labels with fewer than {limit} decoded images: {listed}.",
        _QA_BALANCE,
    ),
    "qa.label_imbalance": _c(
        "the largest label has 10 times as many decoded images as the smallest, or more",
        "The largest label has {ratio:.1f}x as many decoded images as the smallest "
        "({high_label} {high} vs {low_label} {low}).",
        _QA_BALANCE,
    ),
    "qa.duplicates_inflate_labels": _c(
        "labels that have fewer distinct images after merging duplicates",
        "After merging duplicates, these labels have fewer distinct images: {listed}.",
    ),
    "qa.size_differs_by_label": _c(
        "median image size differs between labels by a factor of 2 or more",
        "Median image size differs between labels by {ratio:.1f}x ({high_label} {high:.3g} "
        "MP vs {low_label} {low:.3g} MP): a model can learn the size instead of the content.",
        _QA_SHORTCUT,
    ),
    "qa.format_differs_by_label": _c(
        "the main file format differs between labels",
        "The main file format differs between labels ({listed}): compression artefacts can "
        "become a shortcut.",
        _QA_SHORTCUT,
    ),
    "qa.blur_differs_by_label": _quality_differs("blur"),
    "qa.exposure_differs_by_label": _quality_differs("exposure"),
    "qa.glare_differs_by_label": _quality_differs("glare"),
    "qa.noise_differs_by_label": _quality_differs("noise"),
    "qa.quality_failures": _c(
        "decoded images failing the blur, exposure or glare check",
        "{count} decoded image(s) fail the blur, exposure or glare check under the "
        "thresholds used (see the per-label quality numbers).",
        "Look at the images failing a quality check (blur_verdict, exposure_verdict, "
        "glare_verdict): retake, remove or keep them on purpose.",
    ),
    "qa.mixed_formats": _c(
        "the decoded images have more than one source format",
        "Mixed source formats ({listed}).",
    ),
    "qa.mixed_modes": _c(
        "the decoded images have more than one source pixel mode",
        "Mixed source pixel modes ({listed}): decoding gives 8-bit BGR for all of them.",
    ),
    "qa.advice.group_id": _a(
        "decoded images carry a group_id",
        "Use group_id as the group column when splitting or cross-validating, so identical "
        "and near-identical images never straddle folds.",
    ),
    "qa.summary": _s(
        "one line about a dataset check",
        "{images} distinct image(s) checked, {usable} decoded; {leaks} leak group(s), "
        "{conflicts} label conflict(s), {clusters} near-duplicate cluster(s); {caveats} "
        "caveat(s).",
    ),
    # ---- image records (ImageRecords) ---------------------------------------------------
    "records.empty": _c(
        "the records have no rows",
        "No usable image: the records have no rows.",
    ),
    "records.incomplete": _c(
        "a limit stopped the index or the check: the records are incomplete",
        "A limit stopped the index or the check: the records are INCOMPLETE.",
    ),
    "records.excluded": _c(
        "usable index images left out of the records by their QA status",
        "{count} image(s) are not in the records ({listed}).",
        "Fix or remove the images that were excluded (see the QA), then run again.",
    ),
    "records.leak": _c(
        "rows of a group that has files in more than one split",
        "{count} row(s) belong to a group with files in more than one split: the split "
        "column leaks; split or cross-validate by group_id instead.",
        "Do not use the split column as it is: re-split by group_id.",
    ),
    "records.label_conflict": _c(
        "rows identical or near-identical to images with another label",
        "{count} row(s) are identical or near-identical to images with another label; their "
        "label is the first file's and may be wrong.",
        "Review the rows with label_conflict = true and fix their labels.",
    ),
    "records.unlabelled": _c(
        "rows without a label",
        "{count} row(s) have no label (empty target).",
        "Drop the rows without a label before training a classifier.",
    ),
    "records.single_label": _c(
        "the rows carry only one label",
        "Only one label: nothing to classify.",
    ),
    "records.few_groups": _c(
        "fewer than 5 groups: too few for grouped 5-fold cross-validation",
        "Only {count} group(s): grouped cross-validation needs at least as many groups as folds.",
    ),
    "records.no_features": _c(
        "no feature column was requested",
        "No feature columns were requested.",
    ),
    "records.size_features": _c(
        "the size features are included",
        "Size features are included: when sizes differ by label for reasons other than the "
        "content (devices, sources), a model learns the capture.",
    ),
    "records.quality_features": _c(
        "the quality numbers are included as features",
        "Quality numbers are features: they describe the capture (sharpness, light, noise), "
        "and a model can learn capture differences between labels.",
        parts={"missing": " {count} row(s) have empty quality features (not measured)."},
    ),
    "records.advice.feature_role": _a(
        "the records have rows",
        "Train on the columns whose role is 'feature' (schema.json) and nothing else: "
        "image_id, relpath, split and the qa/meta columns identify or describe files and must "
        "never be model inputs.",
    ),
    "records.advice.target_group": _a(
        "the records have rows",
        "Use label as the target and group_id as the group column (for example GroupKFold), "
        "so identical and near-identical images never straddle folds.",
    ),
    "records.advice.qa_filter": _a(
        "the records have rows",
        "Filter rows on the qa columns (for example blur_verdict, low_detail) if you want; do "
        "not train on them.",
    ),
    "records.advice.baseline": _a(
        "the records have rows",
        "These classical features (colour, texture, edges, HOG) are a baseline; learned "
        "embeddings from a pre-trained network are usually more accurate and are a separate "
        "optional extra, not in this version.",
    ),
    "records.summary": _s(
        "one line about image records",
        "{rows} row(s), {features} feature column(s), {groups} group(s), {excluded} image(s) "
        "excluded; {caveats} caveat(s).",
    ),
}


def _entry(code: str) -> Wording:
    try:
        return WORDING[code]
    except KeyError:
        raise KeyError(f"no wording for code {code!r}: add it to aiimagekit.guidance") from None


def meaning(code: str) -> str:
    """The fixed meaning of ``code``."""
    return _entry(code).meaning


def caveat_text(code: str, *parts: str, **values: Any) -> str:
    """The caveat (or finding) text of ``code`` filled with ``values``, followed by the named
    optional ``parts`` (filled with the same values)."""
    entry = _entry(code)
    if entry.kind not in ("caveat", "finding") or entry.text is None:
        raise KeyError(f"{code!r} is a {entry.kind} entry, not a caveat")
    text = entry.text.format(**values)
    for name in parts:
        text += entry.parts[name].format(**values)
    return text


def next_step_text(code: str, **values: Any) -> str | None:
    """The next step of ``code`` filled with ``values``; ``None`` when it has none."""
    step = _entry(code).next_step
    return None if step is None else step.format(**values)


def summary_text(family: str, **values: Any) -> str:
    """The one-line summary of a result family (``visual_context``, ``dataset``, ``qa``,
    ``records``) filled with ``values``."""
    entry = _entry(f"{family}.summary")
    assert entry.text is not None
    return entry.text.format(**values)


def codes_of_kind(kind: str, prefix: str = "") -> tuple[str, ...]:
    """The codes of one kind (``KINDS``), optionally starting with ``prefix``, sorted."""
    return tuple(sorted(c for c, w in WORDING.items() if w.kind == kind and c.startswith(prefix)))


_TEXTS: dict[str, Any] = {"type": "array", "items": {"type": "string"}}

#: JSON Schema of ``Guidance.to_dict()``, shared by every result schema.
GUIDANCE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["summary", "caveats", "next_steps"],
    "properties": {"summary": {"type": "string"}, "caveats": _TEXTS, "next_steps": _TEXTS},
    "additionalProperties": False,
}


def validate_guidance(data: Any, where: str = "guidance") -> list[str]:
    """Structural check of a ``Guidance.to_dict()`` payload. [] means valid."""
    if not isinstance(data, dict):
        return [f"{where}: not an object"]
    errors = [f"{where}: missing {k}" for k in GUIDANCE_JSON_SCHEMA["required"] if k not in data]
    errors += [
        f"{where}: unknown key {k!r}" for k in data if k not in GUIDANCE_JSON_SCHEMA["required"]
    ]
    if errors:
        return errors
    if not isinstance(data["summary"], str):
        errors.append(f"{where}.summary: not a string")
    for key in ("caveats", "next_steps"):
        if not isinstance(data[key], list) or not all(isinstance(t, str) for t in data[key]):
            errors.append(f"{where}.{key}: not a list of strings")
    return errors
