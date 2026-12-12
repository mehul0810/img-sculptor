"""Reference color estimates need foreground evidence and must leave priors intact otherwise."""
import numpy as np
from PIL import Image, ImageDraw

from img_sculptor.core.schemas import AnatomyGenome
from img_sculptor.vision.image_analyzer import analyze_reference_image


def _front(path, transparent=False):
    background = (240, 240, 240, 0 if transparent else 255)
    image = Image.new("RGBA", (240, 320), background)
    draw = ImageDraw.Draw(image)
    # Deliberately connected front-facing silhouette with different color regions.
    draw.rectangle((106, 18, 134, 52), fill=(90, 58, 40, 255))
    draw.rectangle((108, 31, 132, 61), fill=(194, 145, 117, 255))
    draw.rectangle((82, 61, 158, 149), fill=(68, 87, 62, 255))
    draw.rectangle((95, 149, 145, 285), fill=(52, 57, 66, 255))
    draw.rectangle((94, 285, 146, 305), fill=(45, 35, 30, 255))
    image.save(path)


def test_front_samples_subject_regions_and_face(tmp_path):
    path = tmp_path / "front.png"
    _front(path)
    original = AnatomyGenome()
    analysis, updated = analyze_reference_image(path, original)
    palette = analysis.inferred["clothing_palette"]
    assert palette == {
        "hair_rgb": [90, 58, 40], "jacket_rgb": [68, 87, 62],
        "trouser_rgb": [52, 57, 66], "boot_rgb": [45, 35, 30],
    }
    assert analysis.inferred["sampled_skin_rgb"] == [194.0, 145.0, 117.0]
    assert updated.skin_melanin != original.skin_melanin
    assert "clothing_palette" not in analysis.observed


def test_transparent_background_ignores_hidden_rgb(tmp_path):
    path = tmp_path / "transparent.png"
    _front(path, transparent=True)
    result, _ = analyze_reference_image(path, AnatomyGenome())
    assert result.inferred["clothing_palette"]["jacket_rgb"] == [68, 87, 62]
    assert result.inferred["sampled_skin_rgb"] == [194.0, 145.0, 117.0]


def test_uniform_or_empty_image_retains_priors(tmp_path):
    genome = AnatomyGenome()
    for name, color in (("uniform", (150, 95, 70, 255)), ("empty", (100, 50, 20, 0))):
        path = tmp_path / f"{name}.png"
        Image.new("RGBA", (200, 300), color).save(path)
        analysis, updated = analyze_reference_image(path, genome)
        assert analysis.inferred["clothing_palette"] == {}
        assert analysis.inferred["sampled_skin_rgb"] is None
        assert updated.skin_melanin == genome.skin_melanin
        assert updated.skin_undertone_warmth == genome.skin_undertone_warmth


def test_busy_background_and_cropped_subject_do_not_produce_samples(tmp_path):
    rng = np.random.default_rng(19)
    path = tmp_path / "busy.png"
    Image.fromarray(rng.integers(0, 256, (300, 200, 3), dtype=np.uint8)).save(path)
    analysis, _ = analyze_reference_image(path, AnatomyGenome())
    assert analysis.inferred["clothing_palette"] == {}

    image = Image.new("RGB", (200, 300), "white")
    ImageDraw.Draw(image).rectangle((60, 0, 140, 299), fill=(180, 110, 80))
    path = tmp_path / "cropped.png"
    image.save(path)
    analysis, _ = analyze_reference_image(path, AnatomyGenome())
    assert analysis.inferred["clothing_palette"] == {}
    assert not analysis.inferred["skin_sample_found"]
