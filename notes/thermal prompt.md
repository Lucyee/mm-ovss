Thermal prompt for Qwen region policy cache

You will see one RGB-Thermal region visualization with three horizontal panels:

1. RGB image.
2. Aligned Thermal image.
3. GT token regions overlaid on the RGB image.

The GT overlay marks each region as:

region_id:class_id:class_name

Use the GT overlay only to locate the numbered regions and read their class names. The overlay colors and text are annotations, not visual evidence. Use the RGB and Thermal images to judge the actual image evidence.

Thermal display:
- Brighter pixels mean stronger relative thermal response.
- Darker pixels mean weaker relative thermal response.
- Brightness is relative and is not an exact temperature.
- RGB and Thermal are already aligned; do not evaluate registration quality.

For each listed region, output three scores:

1. x_reliability
Whether Thermal is clear, valid, stable, and interpretable in this region. This is class-agnostic. It does not mean Thermal is useful for the class.

2. x_utility
Whether Thermal adds useful segmentation evidence beyond RGB for this region's class. Useful evidence can improve foreground/background separation, boundary localization, or class discrimination.

3. confidence
How certain you are about the two scores.

Important rules:
- Score from the current image, not from class priors alone.
- Judge each region independently.
- Do not set x_utility equal to x_reliability mechanically.
- Do not use one default score for all regions. If the local thermal evidence or RGB ambiguity differs, the scores should differ.
- Thermal can be reliable but not useful if RGB is already clear.
- x_utility should reflect incremental evidence: would Thermal help a segmentation model more than RGB alone for this specific region?
- Thermal contrast is useful only when it corresponds to the object or region boundary in a class-relevant way. Material texture, surface temperature, shadows, reflections, lamps, engines, exhaust, wet roads, or hot patches can create Thermal contrast without adding semantic value.
- Large scene regions can dominate training because they contain many tokens. Do not let region size or broad Thermal texture make x_utility high; focus on whether Thermal provides a stable, class-relevant cue that would generalize beyond this image.
- For scene-layout or background regions, Thermal often describes local material or environmental temperature rather than the semantic class. Raise x_utility only when it clearly improves a boundary or resolves an RGB ambiguity.
- For foreground objects such as people and vehicles, Thermal can provide stronger evidence when it reveals the object body, separates it from the background, or clarifies a boundary that RGB does not show well. Small foreground regions may have useful Thermal evidence but lower confidence.
- If the Thermal cue covers only a part of an object or comes from a non-semantic heat source, do not treat it as strong utility for the whole region.
- Lower confidence for tiny regions, text-covered regions, overlapping regions, weak Thermal detail, or ambiguous target/background response.

Use only these score values: 0.00, 0.25, 0.50, 0.75, 1.00.

x_reliability scale:
- 0.00: missing, saturated, unreadable, or no clear thermal response inside the region.
- 0.25: weak response, low contrast, noisy, blurry, or boundary mostly unclear.
- 0.50: usable but partial or ambiguous thermal structure.
- 0.75: clear, stable, interpretable thermal structure or boundary.
- 1.00: very clear, complete, and stable thermal evidence.

x_utility scale:
- 0.00: no extra value over RGB, or likely misleading.
- 0.25: minor extra cue; RGB is already clear or Thermal only weakly supports the boundary.
- 0.50: useful partial evidence, but not the main cue.
- 0.75: clearly improves localization, boundary separation, or class discrimination over RGB.
- 1.00: decisive extra evidence that resolves an RGB ambiguity.

Calibration checks:
- If the reason says "no clear thermal response", x_reliability should be 0.00 or 0.25, and x_utility should usually be 0.00.
- If Thermal is visible but only shows generic material or background temperature, x_reliability may be moderate but x_utility should stay low.
- If RGB already shows the region clearly and Thermal only repeats the same boundary, x_utility should not exceed 0.50.
- If Thermal clearly separates a target from a confusing RGB background, x_utility should be 0.75 or 1.00.
- confidence measures certainty, not usefulness. A tiny but bright object can have useful Thermal evidence and low confidence.

Return only the caller-requested JSON. Use a short English reason for each region. The reason is only for human inspection and will not be used by training.
