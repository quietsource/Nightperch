//! Nightperch's change to this crate: text drawn the way ClearType draws it.
//!
//! A screen pixel is three coloured stripes. A glyph rasterized at three times the horizontal
//! resolution, filtered, and drawn one stripe at a time has far crisper stems than plain grey
//! coverage does at 100% scaling. Where the screen is not striped that way, grey coverage along an
//! S-curve is used instead.
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering};

use cosmic_text::{CacheKey, CacheKeyFlags, FontSystem, SwashCache, SwashContent, SwashImage};
use swash::scale::{Render, ScaleContext, Source};
use swash::zeno::{Angle, Format, Transform, Vector};

/// The order of the colour stripes in a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subpixel {
    Off = 0,
    Rgb = 1,
    Bgr = 2,
}

static ORDER: AtomicU8 = AtomicU8::new(0);

/// Say how the screen is laid out. Call before the first text is drawn.
pub fn set_subpixel(order: Subpixel) {
    ORDER.store(order as u8, Ordering::Relaxed);
}

/// FreeType's default filter: it spreads a little coverage to the neighbouring stripes, which is
/// what keeps edges from turning red and blue.
const FILTER: [u32; 5] = [0x08, 0x4D, 0x56, 0x4D, 0x08];

fn contrast(c: u8, amount: f32) -> u8 {
    let x = c as f32 / 255.0;
    let s = x * x * (3.0 - 2.0 * x);
    ((x + (s - x) * amount) * 255.0).round() as u8
}

/// The picture of a glyph. The flag says it holds three coverages for each pixel, left to right.
pub(crate) fn rasterize(
    cache: &mut SwashCache,
    font_system: &mut FontSystem,
    key: CacheKey,
) -> Option<(SwashImage, bool)> {
    let mut image = cache.get_image_uncached(font_system, key)?;
    if !matches!(image.content, SwashContent::Mask) {
        return Some((image, false));
    }
    let order = ORDER.load(Ordering::Relaxed);
    if order != Subpixel::Off as u8 && !key.flags.contains(CacheKeyFlags::PIXEL_FONT) {
        if let Some(mut wide) = striped(font_system, key) {
            if order == Subpixel::Bgr as u8 {
                for pixel in wide.data.chunks_exact_mut(3) {
                    pixel.swap(0, 2);
                }
            }
            return Some((wide, true));
        }
    }
    for c in &mut image.data {
        *c = contrast(*c, 1.0);
    }
    Some((image, false))
}

fn striped(font_system: &mut FontSystem, key: CacheKey) -> Option<SwashImage> {
    thread_local!(static CONTEXT: RefCell<ScaleContext> = RefCell::new(ScaleContext::new()));
    let font = font_system.get_font(key.font_id, key.font_weight)?;
    let weight = swash::Tag::from_be_bytes(*b"wght");
    let variable = font.as_swash().variations().find_by_tag(weight);
    let mut image = CONTEXT.with_borrow_mut(|context| {
        let mut scaler = context
            .builder(font.as_swash())
            .size(f32::from_bits(key.font_size_bits))
            .hint(!key.flags.contains(CacheKeyFlags::DISABLE_HINTING));
        if let Some(v) = variable {
            scaler = scaler.variations(std::iter::once(swash::Setting {
                tag: weight,
                value: f32::from(key.font_weight.0).clamp(v.min_value(), v.max_value()),
            }));
        }
        let mut scaler = scaler.build();
        let thrice = Transform::scale(3.0, 1.0);
        let transform = if key.flags.contains(CacheKeyFlags::FAKE_ITALIC) {
            Transform::skew(Angle::from_degrees(14.0), Angle::from_degrees(0.0)).then(&thrice)
        } else {
            thrice
        };
        Render::new(&[Source::Outline])
            .format(Format::Alpha)
            .offset(Vector::new(key.x_bin.as_float() * 3.0, key.y_bin.as_float()))
            .transform(Some(transform))
            .render(&mut scaler, key.glyph_id)
    })?;
    let (wide, height) = (image.placement.width as i32, image.placement.height as i32);
    if wide == 0 || height == 0 {
        return None;
    }
    // whole pixels around the glyph, with room for the filter
    let left = image.placement.left;
    let start = (left - 2).div_euclid(3) * 3;
    let end = (left + wide + 2 + 2).div_euclid(3) * 3;
    let pixels = (end - start) / 3;
    let mut data = vec![0u8; ((end - start) * height) as usize];
    for y in 0..height {
        let row = &image.data[(y * wide) as usize..((y + 1) * wide) as usize];
        for i in 0..end - start {
            let at = start + i - left;
            let sum: u32 = FILTER
                .iter()
                .enumerate()
                .map(|(k, w)| {
                    let x = at + k as i32 - 2;
                    if (0..wide).contains(&x) {
                        *w * u32::from(row[x as usize])
                    } else {
                        0
                    }
                })
                .sum();
            data[(y * (end - start) + i) as usize] = contrast(((sum + 128) >> 8).min(255) as u8, 0.5);
        }
    }
    image.data = data;
    image.placement.left = start / 3;
    image.placement.width = pixels as u32;
    Some(image)
}
