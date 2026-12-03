"""Extra camera-like augmentations (Albumentations, MIT licence) used by train.py (--noise-p) and by preview_augment.py"""
import albumentations as A


def light_augmentations(flare_p=0.0, shadow_p=0.0, fog_p=0.0):
    """Light effects (reflections, shadows, haze). Pixel-only, masks stay valid. src_radius is small because our crops are about 300 to 640 px wide."""
    out = []
    if flare_p > 0:
        out.append(A.RandomSunFlare(flare_roi=(0, 0, 1, 1), src_radius=120, num_flare_circles_range=(3, 6), p=flare_p))   # bright source with rings, anywhere in the image
    if shadow_p > 0:
        out.append(A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), shadow_intensity_range=(0.3, 0.6), p=shadow_p))   # dark polygon (hand, arm, lamp shadow)
    if fog_p > 0:
        out.append(A.RandomFog(alpha_coef=0.08, fog_coef_range=(0.2, 0.5), p=fog_p))   # low-contrast haze
    return out


def extra_augmentations(p=0.2, flare_p=0.0, shadow_p=0.0, fog_p=0.0):
    """List of Albumentations transforms: the 5 camera effects each with probability p (0 -> none) plus the light effects (flare, shadow, fog)."""
    return camera_augmentations(p) + light_augmentations(flare_p, shadow_p, fog_p)


def camera_augmentations(p=0.2):
    if p <= 0:
        return []
    return [
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=p),     # sensor noise of a high ISO
        A.GaussNoise(std_range=(0.02, 0.08), p=p),                            # std as a fraction of the range (0.02 to 0.08 of 255)
        A.MotionBlur(blur_limit=(3, 9), p=p),                                 # camera or hand shake, kernel 3 to 9 px
        A.ImageCompression(quality_range=(40, 90), p=p),                      # JPEG artefacts (WhatsApp photos)
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=p),
    ]
