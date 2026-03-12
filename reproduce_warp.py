import numpy as np
from PIL import Image, ImageDraw
from skimage import transform, feature, measure
from image_warper import ImageWarper


def create_test_images():
    # Create original image: 200x200 dark background, with a square
    img1 = Image.new('RGBA', (200, 200), color=(30, 30, 30, 255))
    draw1 = ImageDraw.Draw(img1)
    # Draw a non-symmetric shape to verify rotation
    draw1.rectangle([50, 50, 150, 100], fill=(0, 100, 255, 255))  # Blue rectangle
    draw1.ellipse([100, 100, 120, 120], fill=(255, 0, 0, 255))  # Red dot

    # Create edited image: Rotate by 10 degrees and translate by (20, 10)
    # We want img2 to be the "scanned" version which is rotated/shifted.
    # So if we align img2 to img1, we should recover img1.

    # To simulate img2, we take img1, rotate and shift it.
    # PIL rotate rotates around center by default.
    # We want a known transformation.

    # Let's just use a larger canvas to avoid cropping during transformation for img2
    img2_large = Image.new('RGBA', (300, 300), color=(0, 0, 0, 0))
    img2_large.paste(img1, (50, 50))  # Paste in center

    # Rotate 0 degrees (only translation)
    img2_rotated = img2_large.rotate(0, center=(150, 150), translate=(20, 10))

    # Crop back to some size, maybe same as original or different
    img2 = img2_rotated.crop((50, 50, 250, 250))  # 200x200

    # Modify img1 colors slightly so they are different from img2
    draw1.rectangle([50, 50, 150, 100], fill=(0, 120, 255, 255))  # Slightly different Blue
    draw1.ellipse([100, 100, 120, 120], fill=(255, 50, 50, 255))  # Slightly different Red

    # Make background white for feature detection (ORB works on grayscale)
    # But we need to handle alpha.
    # For this test, let's flatten to RGB dark background
    img1_rgb = Image.new("RGB", img1.size, (30, 30, 30))
    img1_rgb.paste(img1, mask=img1.split()[3])

    img2_rgb = Image.new("RGB", img2.size, (50, 30, 50))
    img2_rgb.paste(img2, mask=img2.split()[3])

    return img1_rgb, img2_rgb, img1, img2


def warp_images(original, edited):
    warper = ImageWarper()
    return warper.warp(original, edited)


def main():
    img1_rgb, img2_rgb, img1_orig, img2_orig = create_test_images()

    # We use the RGB versions for feature detection (simulating what the class does)
    # But we warp the RGBA version of img2

    # The class converts to L for detection.
    # And warps the passed 'edited' image.

    warped = warp_images(img1_rgb, img2_orig)

    if warped:
        warped.save('reproduce_warped.png')
        img1_orig.save('reproduce_orig.png')
        img2_orig.save('reproduce_edited.png')
        print("Saved images")

        # Compare warped with original
        # They should be very close
        diff = np.mean(np.abs(np.array(warped.convert('RGB')) - np.array(img1_orig.convert('RGB'))))
        print(f"Mean pixel difference: {diff}")


if __name__ == "__main__":
    main()
