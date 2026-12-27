// The PNG reader the host's own picture reading needs. Everything else in this module writes pixels out
// (a capture, a diff); this is the way back in, so an attached screenshot or chart can be described by the
// X-Ray instead of being refused because the launched model has no vision file beside its weights. The
// five scanline filters are all decoded: a phone screenshot and a browser save use different ones, and
// supporting only the stored path would black out half of what people attach.

use std::io::Read;
use flate2::read::ZlibDecoder;

// A picture bigger than this is not something the X-Ray can say anything useful about, and its pixels
// would cost more memory than the reading is worth: 4096 x 4096 RGBA is 64 MB.
pub(crate) const PNG_MAX_EDGE: u32 = 4096u32;
const IDAT_TAG: [u8; 4] = [73u8, 68u8, 65u8, 84u8];
const IEND_TAG: [u8; 4] = [73u8, 69u8, 78u8, 68u8];

/// Four bytes read as the big-endian number PNG writes them with.
fn be_u32(data: &[u8], at: usize) -> Option<u32> {
    if at + 4usize > data.len() { return None; }
    let wide = (data[at] as u32) << 24u8;
    let wide = wide | ((data[at + 1usize] as u32) << 16u8);
    let wide = wide | ((data[at + 2usize] as u32) << 8u8);
    Some(wide | (data[at + 3usize] as u32))
}

/// The channel count the header's colour type stands for. Grey, RGB and RGBA are what people attach; a
/// CMYK or two-byte-depth picture is answered with nothing rather than with wrong colours.
fn channels_for(bit_depth: u8, colour_type: u8) -> Option<usize> {
    if bit_depth != 8u8 { return None; }
    match colour_type {
        0u8 => Some(1usize),
        2u8 => Some(3usize),
        6u8 => Some(4usize),
        _ => None,
    }
}

/// One scanline put back the way its filter byte says. The filters are differences against the pixel to
/// the left or the row above, so decoding is a walk that keeps both, and every sum wraps at a byte.
fn unfilter(raw: &[u8], width: u32, height: u32, channels: usize) -> Vec<u8> {
    let stride = (width as usize) * channels;
    if raw.len() != (height as usize) * (stride + 1usize) { return Vec::new(); }
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for at in 0..(height as usize) {
        let line_at = at * (stride + 1usize);
        let marker = raw[line_at];
        let src = &raw[line_at + 1usize..line_at + 1usize + stride];
        let up: Vec<u8> = if rows.is_empty() { Vec::<u8>::new() } else { rows[rows.len() - 1usize].clone() };
        let mut line: Vec<u8> = Vec::new();
        for column in 0..stride {
            let coded = src[column];
            let left: i32 = if column >= channels { line[column - channels] as i32 } else { 0i32 };
            let above: i32 = if up.is_empty() { 0i32 } else { up[column] as i32 };
            let value: i32 = match marker {
                0u8 => coded as i32,
                1u8 => (coded as i32) + left,
                2u8 => (coded as i32) + above,
                3u8 => (coded as i32) + ((left + above) / 2i32),
                4u8 => {
                    let upper_left: i32 = if up.is_empty() || column < channels { 0i32 } else { up[column - channels] as i32 };
                    let p = left + above - upper_left;
                    let pa = (p - left).abs();
                    let pb = (p - above).abs();
                    let pc = (p - upper_left).abs();
                    let chosen: i32 = if pa <= pb && pa <= pc { left } else if pb <= pc { above } else { upper_left };
                    (coded as i32) + chosen
                },
                // A filter byte outside the five is a broken file, not a picture to guess at.
                _ => -1i32,
            };
            if value < 0i32 { return Vec::new(); }
            line.push((value % 256i32) as u8);
        }
        rows.push(line);
    }
    let mut flat: Vec<u8> = Vec::new();
    for row in rows { flat.extend_from_slice(&row[..]); }
    flat
}

/// The pixels of a PNG file, as the X-Ray reads them. None is answered for anything this reader cannot
/// hold honestly: not a PNG, an interlaced scan order, a colour type it would have to guess.
pub(crate) fn png_pixels(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") { return None; }
    if bytes.len() < 33usize { return None; }
    let Some(width) = be_u32(&bytes[..], 16usize) else { return None };
    let Some(height) = be_u32(&bytes[..], 20usize) else { return None };
    if width == 0u32 || height == 0u32 { return None; }
    if width > PNG_MAX_EDGE || height > PNG_MAX_EDGE { return None; }
    let Some(channels) = channels_for(bytes[24], bytes[25]) else { return None };
    // Interlaced pictures are read as one pass: an Adam7 file would need seven interleaved scans, and
    // describing it from a merged guess is worse than saying this reader does not do that layout.
    if bytes[28] != 0u8 { return None; }
    let mut packed: Vec<u8> = Vec::new();
    let mut at = 8usize;
    loop {
        if at + 8usize > bytes.len() { break; }
        let Some(length) = be_u32(&bytes[..], at) else { return None };
        let tag = [bytes[at + 4usize], bytes[at + 5usize], bytes[at + 6usize], bytes[at + 7usize]];
        // A chunk is its length, its four-letter kind, then the data: eight bytes of header, not twelve.
        let payload_at = at + 8usize;
        let size: usize = length as usize;
        if payload_at + size > bytes.len() { return None; }
        if tag == IDAT_TAG { packed.extend_from_slice(&bytes[payload_at..payload_at + size]); }
        if tag == IEND_TAG { break; }
        at = payload_at + size + 4usize;
    }
    // The decompressed scanlines are exactly one filter byte per row plus the row's pixels, so the size is
    // known from the IHDR. Capping at that exact size means a bomb that inflates past it is rejected before
    // it can grow, and the buffer never grows beyond the ceiling.
    let expected = (height as usize) * (1usize + (width as usize) * channels);
    let mut decoder = ZlibDecoder::new(&packed[..]);
    let mut raw: Vec<u8> = Vec::new();
    let mut capped = (&mut decoder).take((expected + 1usize) as u64);
    if capped.read_to_end(&mut raw).is_err() {
        return None;
    }
    if raw.len() > expected {
        return None;
    }
    let rows = unfilter(&raw[..], width, height, channels);
    if rows.is_empty() { return None; }
    // Grey and RGB become RGBA on the way out: the X-Ray reads one stride per pixel either way.
    let mut rgba: Vec<u8> = Vec::new();
    for row_at in 0..(height as usize) {
        for column in 0..(width as usize) {
            let at = (row_at * (width as usize) + column) * channels;
            match channels {
                1usize => { rgba.push(rows[at]); rgba.push(rows[at]); rgba.push(rows[at]); rgba.push(255u8); },
                3usize => { rgba.push(rows[at]); rgba.push(rows[at + 1usize]); rgba.push(rows[at + 2usize]); rgba.push(255u8); },
                _ => { rgba.push(rows[at]); rgba.push(rows[at + 1usize]); rgba.push(rows[at + 2usize]); rgba.push(rows[at + 3usize]); },
            }
        }
    }
    Some((width, height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{crc32, png_rgba};
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    /// A whole PNG file this reader can be pointed at: the header it would state plus one IDAT carrying
    /// scanlines that already have their filter bytes, which is what unfilter expects to find.
    fn frame(width: u32, height: u32, colour_type: u8, raw: &[u8], interlace: u8) -> Vec<u8> {
        let mut info: Vec<u8> = Vec::new();
        info.extend_from_slice(&width.to_be_bytes());
        info.extend_from_slice(&height.to_be_bytes());
        info.push(8u8);
        info.push(colour_type);
        info.push(0u8);
        info.push(0u8);
        info.push(interlace);
        let encoder = ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        let mut holder = encoder;
        if holder.write_all(&raw[..]).is_err() { return Vec::new(); }
        let packed = holder.finish().expect("close the zlib stream");
        let mut png: Vec<u8> = vec![0x89u8, 80u8, 78u8, 71u8, 13u8, 10u8, 26u8, 10u8];
        png.extend_from_slice(&chunk(b"IHDR", &info[..]));
        png.extend_from_slice(&chunk(&IDAT_TAG, &packed[..]));
        png.extend_from_slice(&chunk(&IEND_TAG, &Vec::<u8>::new()[..]));
        png
    }

    fn chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out: Vec<u8> = (payload.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32(&[kind, payload].concat()).to_be_bytes());
        out
    }

    #[test]
    fn a_picture_this_release_writes_reads_back_through_itself() {
        let rgba = [10u8, 20u8, 30u8, 255u8, 40u8, 50u8, 60u8, 255u8, 70u8, 80u8, 90u8, 255u8, 100u8, 110u8, 120u8, 255u8];
        let png = png_rgba(2i32, 2i32, &rgba[..]);
        let Some((wide, tall, pixels)) = png_pixels(&png[..]) else { assert!(false, "{}", "the reader could not read its own picture"); return };
        assert_eq!(wide, 2u32, "the width the header states");
        assert_eq!(tall, 2u32, "and its height survive the walk");
        assert_eq!(&pixels[..], &rgba[..], "every byte of a picture this release writes comes back unchanged");
    }

    #[test]
    fn a_grey_picture_becomes_rgba_rather_than_a_wrong_colour() {
        let png = frame(2u32, 1u32, 0u8, &[0u8, 7u8, 90u8], 0u8);
        let Some((wide, tall, pixels)) = png_pixels(&png[..]) else { assert!(false, "{}", "the reader could not read its grey file"); return };
        assert_eq!(wide, 2u32, "two grey pixels wide");
        assert_eq!(tall, 1u32, "one row tall");
        assert_eq!(&pixels[..], [7u8, 7u8, 7u8, 255u8, 90u8, 90u8, 90u8, 255u8], "grey is repeated into the three channels");
    }

    #[test]
    fn a_sub_filter_row_is_put_back_against_the_pixel_to_its_left() {
        // row: 10, 30, 10 -> encoded with Sub: 10, 20, -20 (which wraps to 236)
        let png = frame(3u32, 1u32, 0u8, &[1u8, 10u8, 20u8, 236u8], 0u8);
        let Some((_wide, _tall, pixels)) = png_pixels(&png[..]) else { assert!(false, "{}", "the reader could not read its sub file"); return };
        assert_eq!(&pixels[..], [10u8, 10u8, 10u8, 255u8, 30u8, 30u8, 30u8, 255u8, 10u8, 10u8, 10u8, 255u8], "the row rebuilds from its differences");
    }

    #[test]
    fn an_up_filter_row_is_put_back_against_the_row_above_it() {
        let png = frame(2u32, 2u32, 0u8, &[0u8, 10u8, 20u8, 2u8, 5u8, 7u8], 0u8);
        let Some((_wide, _tall, pixels)) = png_pixels(&png[..]) else { assert!(false, "{}", "the reader could not read its up file"); return };
        assert_eq!(&pixels[..], [10u8, 10u8, 10u8, 255u8, 20u8, 20u8, 20u8, 255u8, 15u8, 15u8, 15u8, 255u8, 27u8, 27u8, 27u8, 255u8], "the second row adds the first");
    }

    #[test]
    fn a_file_that_is_not_a_png_is_refused_and_not_guessed() {
        assert_eq!(png_pixels(&b"not a picture at all"[..]), None, "no signature means no picture");
        let short = vec![0x89u8, 80u8, 78u8, 71u8, 13u8, 10u8, 26u8, 10u8];
        assert_eq!(png_pixels(&short[..]), None, "a signature alone is not a header to read");
    }

    #[test]
    fn an_interlaced_layout_is_named_as_unsupported() {
        let png = frame(2u32, 1u32, 0u8, &[0u8, 4u8, 8u8], 0u8);
        if png_pixels(&png[..]).is_none() { assert!(false, "{}", "the guard could not build its file"); return }
        let mut interlaced = png.clone();
        interlaced[28] = 1u8;
        assert_eq!(png_pixels(&interlaced[..]), None, "Adam7 scan order is answered with nothing rather than a merged guess");
    }

    #[test]
    fn an_idat_that_inflates_past_the_scanlines_is_rejected() {
        // The scanlines are exactly one filter byte per row plus the row's pixels; an IDAT that inflates
        // past that exact size is a bomb, so it is refused rather than read.
        let png = frame(2u32, 1u32, 0u8, &[0u8, 1u8, 2u8, 3u8], 0u8);
        assert_eq!(png_pixels(&png[..]), None, "an inflated stream larger than the scanlines is refused");
    }
}
