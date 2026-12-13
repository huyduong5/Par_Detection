"""One sampled transform for both images. No random crop/erasing in paired study."""
import random
from PIL import ImageOps, ImageEnhance
import torchvision.transforms.functional as F
from aq_visibility.dataset.clip_dataset import PadToFixedSize
from aq_visibility.dataset.region_utils import vertical_region_box

MEAN = (.48145466, .4578275, .40821073)
STD = (.26862954, .26130258, .27577711)


class StudyTransform:
    def __init__(self, train=False, height=448, width=448, occ_aug=False):
        self.train, self.occ_aug = train, occ_aug
        self.pad = PadToFixedSize(height, width)

    def pair(self, clean, occluded):
        if clean.size != occluded.size:
            raise ValueError('Pair image dimensions differ')
        flip = self.train and random.random() < .5
        brightness = random.uniform(.8, 1.2) if self.train else 1.
        def apply(image):
            image = image.copy()
            if flip:
                image = ImageOps.mirror(image)
            image = ImageEnhance.Brightness(image).enhance(brightness)
            return F.normalize(F.to_tensor(self.pad(image)), MEAN, STD)
        return apply(clean), apply(occluded)

    def __call__(self, image):
        # Standard region augmentation is done before padding, on person image.
        if self.train and self.occ_aug and random.random() < .5:
            image = image.copy()
            box = vertical_region_box(*image.size, random.choice(('head', 'upper', 'lower', 'shoes')))
            image.paste((0, 0, 0), box)
        return self.pair(image, image)[0]
