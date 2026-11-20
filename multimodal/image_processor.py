from PIL import Image

_processor = None
_model = None


def _load_model():
    """Lazy-load BLIP model only when first needed."""
    global _processor, _model
    if _processor is None or _model is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )


def image_to_text(image_path):
    _load_model()

    image = Image.open(image_path)

    inputs = _processor(image, return_tensors="pt")

    output = _model.generate(**inputs)

    caption = _processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption