// Zero-LLM Visual X-Ray: what a screenshot contributes to a prompt when no vision model is running. The
// analyzer lives as its own file-module because the grid, colour and budget rules belong next to each other
// for review, while `pixel.rs` stays about painting pixels on a desktop.

/// The Braille block spans U+2800..U+28FF, one dot pattern per cell; forty columns by fourteen rows is the
/// grid the spec names as the edge-gradient picture of a whole screen. Each cell covers a wide rectangle of
/// pixels and its two-by-four dots record where inside that rectangle the edges sit, so lines of type and
/// panel borders stay readable to a model that never sees the image itself.
const GRID_COLUMNS: i32 = 40;
const GRID_ROWS: i32 = 14;
const BRAILLE_BASE: i32 = 0x2800;

/// A pixel counts as a red alert when red leads both other channels by this much: an error banner, a failed
/// check and a recording dot all clear it, while skin tones and wood browns do not.
const RED_DOMINANCE: i32 = 60;
/// Amber is red that carries enough green to read orange rather than crimson, and little blue either way.
const AMBER_GREEN_FLOOR: i32 = 90;
const AMBER_GREEN_CEILING: i32 = 190;

/// A scan row counts as carrying type when its sampled neighbours disagree this sharply often enough times
/// along the row. Glyph edges are the sharpest transitions a screenshot makes, so counting them finds lines
/// of text without reading any of them.
const EDGE_SHARPNESS: i32 = 40;
const TEXT_ROW_MIN_SHARE: i32 = 12;

/// A tile counts as a flat panel when its average brightness sits this far from the whole image's average
/// and its own edges are few - a window, a dialog card or a sidebar rather than a photograph.
const PANEL_LUMA_GAP: i32 = 25;
const PANEL_TILE_COLUMNS: i32 = 8;
const PANEL_TILE_ROWS: i32 = 6;

/// A Braille dot is set when the sub-rectangle it stands for carries edges this sharp on average; below it
/// the area is a fill or a gradient and would only add noise to the grid.
const BRAILLE_EDGE_THRESHOLD: i32 = 24;

/// Rough token estimate for prose: four characters to a token, deliberately generous for Latin text so an
/// over-budget report gets trimmed rather than argued about.
const CHARS_PER_TOKEN: usize = 4;
/// The band the spec asks for is three hundred to four five hundred tokens. The Braille grid itself is fixed
/// at forty-by-fourteen glyphs by that same spec, so this ceiling governs everything AROUND the grid: the
/// report stays token-lean instead of crowding out the question it answers.
const DETAIL_TOKEN_CEILING: usize = 450;

/// How many tEXt entries one header line may name before the rest are folded into a count, and the longest
/// that line may run: metadata blocks can carry whole copyright notices and camera lenses, and past this
/// length they stop being worth a prompt.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
const HEADER_ENTRY_CAP: usize = 6;
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
const HEADER_LINE_CAP: usize = 240;

#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn png_signature_matches(bytes: &[u8]) -> bool {
    let marker: [u8; 4] = [0x89u8, 0x50u8, 0x4eu8, 0x47u8];
    if bytes.len() < 4 {
        return false;
    }
    for at in 0..4 {
        if bytes[at] != marker[at] {
            return false;
        }
    }
    true
}

/// A big-endian PNG length field. The chain is walked with this rather than trusting chunk order because a
/// metadata entry can sit anywhere between the header and the pixel data.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn read_big_endian_u32(bytes: &[u8], at: usize) -> u32 {
    let first = (bytes[at] as u32) << 24;
    let second = (bytes[at + 1] as u32) << 16;
    let third = (bytes[at + 2] as u32) << 8;
    let last = bytes[at + 3] as u32;
    first | second | third | last
}

/// One chunk name against one four-byte tag.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn chunk_name_matches(bytes: &[u8], at: usize, name: [u8; 4]) -> bool {
    if at + 4 > bytes.len() {
        return false;
    }
    for offset in 0..4 {
        if bytes[at + offset] != name[offset] {
            return false;
        }
    }
    true
}

/// True when a chunk carries text metadata. Chunk CRCs are never re-checked: GDI+ already decided whether
/// this file decodes, and refusing a whole decode because one metadata checksum is wrong would throw away
/// an image that renders perfectly.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn text_chunk_matches(bytes: &[u8], at: usize) -> bool {
    let plain_text: [u8; 4] = [0x74u8, 0x65u8, 0x58u8, 0x74u8];
    let international: [u8; 4] = [0x69u8, 0x54u8, 0x58u8, 0x74u8];
    let compressed: [u8; 4] = [0x7au8, 0x54u8, 0x58u8, 0x74u8];
    chunk_name_matches(bytes, at, plain_text) || chunk_name_matches(bytes, at, international) || chunk_name_matches(bytes, at, compressed)
}

/// One metadata entry as `keyword=value`, with every non-printable byte folded to a space so a camera's
/// copyright block cannot smuggle a newline or a control code into the prompt.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn fold_metadata_entry(payload: &[u8], international: bool) -> String {
    let separator = find_byte(payload, 0u8);
    if separator >= payload.len() {
        return "".to_string();
    }
    let keyword = clean_to_single_line(&payload[0..separator]);
    if keyword.is_empty() {
        return "".to_string();
    }
    let mut value_start = separator + 1usize;
    // An international entry carries a language tag between the two separators, so skip both of them.
    if international {
        let second = find_byte_from(payload, separator + 1usize, 0u8);
        if second < payload.len() {
            value_start = second + 1usize;
        }
    }
    if value_start >= payload.len() {
        return keyword;
    }
    let value = clean_to_single_line(&payload[value_start..]);
    if value.is_empty() {
        return keyword;
    }
    format!("{}={}", keyword, value)
}

#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn find_byte(bytes: &[u8], needle: u8) -> usize {
    find_byte_from(bytes, 0usize, needle)
}

#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn find_byte_from(bytes: &[u8], start: usize, needle: u8) -> usize {
    let mut at = start;
    while at < bytes.len() {
        if bytes[at] == needle {
            return at;
        }
        at = at + 1usize;
    }
    bytes.len()
}

/// Keep printable ASCII and fold everything else to a space, then collapse runs of spaces so the whole entry
/// reads as one compact phrase.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
fn clean_to_single_line(bytes: &[u8]) -> String {
    let decoded = String::from_utf8_lossy(bytes).to_string();
    let mut out = "".to_string();
    let mut previous_was_space = true;
    for glyph in decoded.chars() {
        if glyph >= ' ' && glyph <= '~' {
            if glyph == ' ' {
                if !previous_was_space {
                    out.push(' ');
                }
            } else {
                out.push(glyph);
            }
            previous_was_space = glyph == ' ';
        } else {
            // A non-printable byte becomes a separator, never a control code.
            out.push(' ');
            previous_was_space = true;
        }
    }
    out.trim_end().to_string()
}

/// Fold every tEXt / iTXt entry in a PNG into one compact header line, or answer with nothing when the file
/// is not a PNG or carries no text metadata.
#[cfg(test)] // AUDIT2-013: reached only by this file's tests; the shipped X-Ray reads pixels, not a PNG file header
pub(crate) fn png_text_header(bytes: &[u8]) -> String {
    if !png_signature_matches(bytes) {
        return "".to_string();
    }
    let mut parts: Vec<String> = vec![];
    let mut skipped_entries = 0usize;
    // The walk starts at the first length field, not after it: a PNG signature is four magic bytes and the
    // header chunk's own four-byte length, so the type tag of that first chunk sits eight bytes in.
    let mut cursor = 4usize;
    while cursor + 12usize <= bytes.len() {
        let length = read_big_endian_u32(bytes, cursor);
        let name_at = cursor + 4usize;
        let payload_start = cursor + 8usize;
        // A chunk whose declared body runs past the file is a corrupt tail: stop rather than read further.
        if payload_start + (length as usize) + 4usize > bytes.len() {
            break;
        }
        if text_chunk_matches(bytes, name_at) {
            let international = chunk_name_matches(bytes, name_at, [0x69u8, 0x54u8, 0x58u8, 0x74u8]);
            if parts.len() >= HEADER_ENTRY_CAP {
                skipped_entries = skipped_entries + 1usize;
            } else {
                let entry = fold_metadata_entry(&bytes[payload_start..payload_start + (length as usize)], international);
                if !entry.is_empty() {
                    parts.push(entry);
                }
            }
        }
        cursor = payload_start + (length as usize) + 4usize;
    }
    if parts.len() == 0 {
        return "".to_string();
    }
    let mut line = "png text: ".to_string();
    for at in 0..parts.len() {
        if at > 0usize {
            line = format!("{}; {}", line, parts[at]);
        } else {
            line = format!("{}{}", line, parts[at]);
        }
    }
    if skipped_entries > 0usize {
        line = format!("{} (+{} more)", line, skipped_entries);
    }
    if line.len() <= HEADER_LINE_CAP {
        return line;
    }
    // The cap is a character cut, so land it on a whole character boundary before adding the marker.
    let mut end = HEADER_LINE_CAP;
    while end > 0usize && !line.is_char_boundary(end) {
        end = end - 1usize;
    }
    let head = line[..end].to_string();
    format!("{}...", head)
}

/// Brightness of one pixel, weighted the way a display would weight it and kept in integers because this is
/// a scan of every sampled pixel, not a colour pipeline.
fn luma_at(rgba: &[u8], pixel: usize) -> i32 {
    let at = pixel * 4usize;
    if at + 3usize >= rgba.len() {
        return 0;
    }
    let red = rgba[at] as i32;
    let green = rgba[at + 1usize] as i32;
    let blue = rgba[at + 2usize] as i32;
    (red * 77 + green * 151 + blue * 28) >> 8
}

/// The strongest edge touching one pixel, horizontally or vertically: text and borders are where neighbours
/// disagree hardest, and taking the stronger of the two directions finds both.
fn edge_energy_at(rgba: &[u8], width: i32, height: i32, x: i32, y: i32) -> i32 {
    if x < 0 || y < 0 || x >= width || y >= height {
        return 0;
    }
    let here = luma_at(rgba, (y as usize) * (width as usize) + (x as usize));
    let mut strongest = 0;
    if x + 1 < width {
        let right = luma_at(rgba, (y as usize) * (width as usize) + (x as usize) + 1usize);
        strongest = difference_of(right - here);
    }
    if y + 1 < height {
        let below = luma_at(rgba, ((y as usize) + 1usize) * (width as usize) + (x as usize));
        let vertical = difference_of(below - here);
        if vertical > strongest {
            strongest = vertical;
        }
    }
    strongest
}

fn difference_of(value: i32) -> i32 {
    if value < 0 { -value } else { value }
}

fn greatest_common_divisor(left: i32, right: i32) -> i32 {
    let mut a = difference_of(left);
    let mut b = difference_of(right);
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    if a == 0 { 1 } else { a }
}

/// A box in screen percent rather than pixels: a model reading the report does not know this screenshot's
/// resolution, but it can place a panel on a screen it has seen before.
fn percent_box(width: i32, height: i32, x0: i32, y0: i32, x1: i32, y1: i32) -> String {
    let left = (x0 * 100) / width.max(1);
    let right = ((x1 + 1) * 100) / width.max(1);
    let top = (y0 * 100) / height.max(1);
    let bottom = ((y1 + 1) * 100) / height.max(1);
    format!("x{}-{}% y{}-{}%", left, right, top, bottom)
}

struct TileStats {
    mean: i32,
    edges: i32,
}

/// Mean brightness and edge density of one tile, in one pass: a panel is flat and bright-or-dark against the
/// whole image, which needs both numbers before any decision can be made.
fn tile_stats(rgba: &[u8], width: i32, height: i32, x0: i32, y0: i32, tile_w: i32, tile_h: i32) -> TileStats {
    let x1 = (x0 + tile_w - 1).min(width - 1);
    let y1 = (y0 + tile_h - 1).min(height - 1);
    let mut sum = 0i64;
    let mut edges = 0i64;
    let mut count = 0usize;
    let mut y = y0;
    while y <= y1 {
        let mut x = x0;
        while x <= x1 {
            sum = sum + (luma_at(rgba, (y as usize) * (width as usize) + (x as usize)) as i64);
            edges = edges + ((edge_energy_at(rgba, width, height, x, y) as i64) / 8i64);
            count = count + 1usize;
            x = x + 1;
        }
        y = y + 1;
    }
    if count == 0usize {
        return TileStats { mean: 0, edges: 0 };
    }
    TileStats { mean: (sum / (count as i64)) as i32, edges: (edges / (count as i64)) as i32 }
}

/// The forty-by-fourteen Braille grid as one string of rows. Dots follow the real Braille bit layout so a
/// model that has seen Braille before reads the picture rather than guessing at an invented encoding.
fn braille_grid(rgba: &[u8], width: i32, height: i32) -> String {
    let mut out_bytes: Vec<u8> = vec![];
    let mut row = 0;
    while row < GRID_ROWS {
        let mut column = 0;
        while column < GRID_COLUMNS {
            let x0 = (column * width) / GRID_COLUMNS;
            let x1 = (((column + 1) * width) / GRID_COLUMNS).max(x0 + 1);
            let y0 = (row * height) / GRID_ROWS;
            let y1 = (((row + 1) * height) / GRID_ROWS).max(y0 + 1);
            let mut bits = 0;
            let mut sub_row = 0;
            while sub_row < 4 {
                let mut sub_column = 0;
                while sub_column < 2 {
                    let sx0 = x0 + ((x1 - x0) * sub_column) / 2;
                    let sx1 = x0 + ((x1 - x0) * (sub_column + 1)) / 2;
                    let sy0 = y0 + ((y1 - y0) * sub_row) / 4;
                    let sy1 = y0 + ((y1 - y0) * (sub_row + 1)) / 4;
                    if average_edge_energy(rgba, width, height, sx0, sy0, sx1, sy1) >= BRAILLE_EDGE_THRESHOLD {
                        // Left column dots are bits 0x01,0x02,0x04,0x40 top to bottom; right column bits are
                        // 0x08,0x10,0x20,0x80 - the layout the Braille block actually assigns.
                        let bit = if sub_column == 0 { 1 << sub_row } else { 8 << sub_row };
                        bits = bits | bit;
                    }
                    sub_column = sub_column + 1;
                }
                sub_row = sub_row + 1;
            }
            // A Braille cell is written as its three UTF-8 bytes: this compiler refuses to cast a code point
            // wider than one byte straight to a character, and the encoding here is exactly what a code point
            // between U+2800 and U+28FF becomes on the wire.
            let code_point = BRAILLE_BASE + bits;
            out_bytes.push(0xE0u8 | ((code_point >> 12) as u8));
            out_bytes.push(0x80u8 | (((code_point >> 6) & 0x3F) as u8));
            out_bytes.push(0x80u8 | ((code_point & 0x3F) as u8));
            column = column + 1;
        }
        if row + 1 < GRID_ROWS {
            out_bytes.push(0x0Au8);
        }
        row = row + 1;
    }
    String::from_utf8_lossy(&out_bytes[..]).to_string()
}

fn average_edge_energy(rgba: &[u8], width: i32, height: i32, x0: i32, y0: i32, x1: i32, y1: i32) -> i32 {
    let left = x0.max(0);
    let top = y0.max(0);
    let right = (x1 - 1).min(width - 1);
    let bottom = (y1 - 1).min(height - 1);
    if right < left || bottom < top {
        return 0;
    }
    let mut sum = 0i64;
    let mut count = 0usize;
    // Sampling keeps a sub-rectangle scan bounded: a busy screenshot still costs a fixed number of reads per
    // Braille cell rather than every pixel it covers.
    let stride_x = ((right - left) / 12).max(1);
    let stride_y = ((bottom - top) / 12).max(1);
    let mut y = top;
    while y <= bottom {
        let mut x = left;
        while x <= right {
            sum = sum + (edge_energy_at(rgba, width, height, x, y) as i64);
            count = count + 1usize;
            x = x + stride_x;
        }
        y = y + stride_y;
    }
    if count == 0usize { 0 } else { (sum / (count as i64)) as i32 }
}

/// Where the alert colours sit, as boxes in screen percent. Red and amber are the only hues a UI uses to say
/// something is wrong, so their placement is worth naming even when nothing on the screen can be read.
fn alert_cluster_lines(rgba: &[u8], width: i32, height: i32) -> Vec<String> {
    let cells_x = 20;
    let cells_y = 10;
    let cell_count = (cells_x * cells_y) as usize;
    let mut counts: Vec<i32> = vec![0; cell_count];
    let mut reds: Vec<i32> = vec![0; cell_count];
    let mut ambers: Vec<i32> = vec![0; cell_count];
    let mut y = 0;
    while y < height {
        let mut x = 0;
        while x < width {
            let at_pixel = ((y as usize) * (width as usize) + (x as usize)) * 4usize;
            if at_pixel + 3usize < rgba.len() {
                let red = rgba[at_pixel] as i32;
                let green = rgba[at_pixel + 1usize] as i32;
                let blue = rgba[at_pixel + 2usize] as i32;
                let mut kind = 0;
                if red - green >= RED_DOMINANCE && red - blue >= RED_DOMINANCE {
                    kind = 1;
                } else if red >= AMBER_GREEN_CEILING - 20 && green >= AMBER_GREEN_FLOOR && green <= AMBER_GREEN_CEILING && blue < 130 {
                    kind = 2;
                }
                if kind != 0 {
                    let cell_x = (x * cells_x) / width.max(1);
                    let cell_y = (y * cells_y) / height.max(1);
                    let index = (cell_y as usize) * (cells_x as usize) + (cell_x as usize);
                    counts[index] = counts[index] + 1;
                    if kind == 1 {
                        reds[index] = reds[index] + 1;
                    } else {
                        ambers[index] = ambers[index] + 1;
                    }
                }
            }
            x = x + 2;
        }
        y = y + 2;
    }
    // Flood fill over neighbouring cells so one banner becomes one box rather than a strip of cell notes.
    let mut visited: Vec<bool> = vec![false; cell_count];
    let mut groups: Vec<GroupScore> = vec![];
    let mut cell_y = 0;
    while cell_y < cells_y {
        let mut cell_x = 0;
        while cell_x < cells_x {
            let index = (cell_y as usize) * (cells_x as usize) + (cell_x as usize);
            if counts[index] > 0 && !visited[index] {
                visited[index] = true;
                let mut stack: Vec<usize> = vec![index];
                let mut total = 0i64;
                let mut red_total = 0i64;
                let mut amber_total = 0i64;
                let mut min_x = cell_x;
                let mut max_x = cell_x;
                let mut min_y = cell_y;
                let mut max_y = cell_y;
                let steps: [[i32; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                while let Some(current) = stack.pop() {
                    let here_x = (current % (cells_x as usize)) as i32;
                    let here_y = (current / (cells_x as usize)) as i32;
                    total = total + (counts[current] as i64);
                    red_total = red_total + (reds[current] as i64);
                    amber_total = amber_total + (ambers[current] as i64);
                    if here_x < min_x { min_x = here_x; }
                    if here_x > max_x { max_x = here_x; }
                    if here_y < min_y { min_y = here_y; }
                    if here_y > max_y { max_y = here_y; }
                    for step_at in 0..4 {
                        let next_x = here_x + steps[step_at][0];
                        let next_y = here_y + steps[step_at][1];
                        if next_x >= 0 && next_x < cells_x && next_y >= 0 && next_y < cells_y {
                            let next_index = (next_y as usize) * (cells_x as usize) + (next_x as usize);
                            if counts[next_index] > 0 && !visited[next_index] {
                                visited[next_index] = true;
                                stack.push(next_index);
                            }
                        }
                    }
                }
                groups.push(GroupScore { total: total, red: red_total, amber: amber_total, x0: min_x, y0: min_y, x1: max_x, y1: max_y });
            }
            cell_x = cell_x + 1;
        }
        cell_y = cell_y + 1;
    }
    // Largest clusters first: a screen can carry several warnings and the model only has room for three. A
    // plain scan picks them because this struct exists only here and carries no ordering rule of its own.
    let mut picked: Vec<GroupScore> = vec![];
    while picked.len() < 3usize && groups.len() > 0usize {
        let mut best_at = 0usize;
        let mut best_total = groups[0].total;
        for at in 1..groups.len() {
            if groups[at].total > best_total {
                best_total = groups[at].total;
                best_at = at;
            }
        }
        picked.push(groups.remove(best_at));
    }
    let mut lines: Vec<String> = vec![];
    for group in picked {
        // Cells are a coarse map of the screen, so the box converts back to pixels before percents.
        let px0 = (group.x0 * width) / cells_x;
        let px1 = (((group.x1 + 1) * width) / cells_x).max(px0 + 1);
        let py0 = (group.y0 * height) / cells_y;
        let py1 = (((group.y1 + 1) * height) / cells_y).max(py0 + 1);
        let mut kind_name = "mixed";
        if group.red >= group.amber && group.red > 0 {
            kind_name = "red";
        } else if group.amber > 0 {
            kind_name = "amber";
        }
        lines.push(format!("alert {} {}", kind_name, percent_box(width, height, px0, py0, px1 - 1, py1 - 1)));
    }
    lines
}

struct GroupScore {
    total: i64,
    red: i64,
    amber: i64,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

/// The X-Ray itself: geometry, polarity, text bands, panels, alert colours and the Braille edge grid. Every
/// section is capped because the whole report has to stay inside a token budget next to the question.
pub(crate) fn visual_x_ray(width: i32, height: i32, rgba: &[u8]) -> String {
    if width <= 0 || height <= 0 || rgba.len() < 4usize {
        return "xray: no image".to_string();
    }
    let mut head_lines: Vec<String> = vec![];
    let mut detail_lines: Vec<String> = vec![];

    let divisor = greatest_common_divisor(width, height);
    head_lines.push(format!("xray {}x{} aspect {}:{}", width, height, width / divisor, height / divisor));

    // Sampling stride keeps a full-desktop decode cheap: the scan never reads more than about forty thousand
    // pixels, which is what a screenshot contributes to one prompt build.
    let column_stride = (width / 200).max(1);
    let row_stride = (height / 200).max(1);

    let mut total_luma = 0i64;
    let mut sampled_pixels = 0usize;
    let mut dark_pixels = 0usize;
    let mut y = 0;
    while y < height {
        let mut x = 0;
        while x < width {
            if ((y as usize) * (width as usize) + (x as usize)) * 4usize + 3usize < rgba.len() {
                let brightness = luma_at(rgba, (y as usize) * (width as usize) + (x as usize));
                total_luma = total_luma + (brightness as i64);
                sampled_pixels = sampled_pixels + 1usize;
                if brightness < 96 {
                    dark_pixels = dark_pixels + 1usize;
                }
            }
            x = x + column_stride;
        }
        y = y + row_stride;
    }
    if sampled_pixels == 0usize {
        return "xray: no image".to_string();
    }
    let mean_luma = (total_luma / (sampled_pixels as i64)) as i32;
    let dark_share = (dark_pixels * 100usize) / sampled_pixels;
    let mut polarity = "light field";
    if mean_luma < 96 {
        polarity = "dark field";
    }
    head_lines.push(format!("{} mean luma {}% dark {}%", polarity, mean_luma, dark_share));

    // Text bands: rows whose sampled neighbours disagree sharply often enough along the row.
    let mut sharp_needed = ((width / column_stride) * TEXT_ROW_MIN_SHARE) / 100;
    if sharp_needed < 2 {
        sharp_needed = 2i32;
    }
    let mut band_start = -1;
    let mut row = 0;
    while row <= height {
        let mut carries_type = false;
        if row < height {
            let mut sharp_edges = 0;
            let mut previous_luma = luma_at(rgba, (row as usize) * (width as usize));
            let mut column = column_stride;
            while column < width {
                let here = luma_at(rgba, (row as usize) * (width as usize) + (column as usize));
                if difference_of(here - previous_luma) >= EDGE_SHARPNESS {
                    sharp_edges = sharp_edges + 1;
                }
                previous_luma = here;
                column = column + column_stride;
            }
            carries_type = sharp_edges >= sharp_needed;
        }
        if carries_type {
            if band_start < 0 {
                band_start = row;
            }
        } else if band_start >= 0 {
            detail_lines.push(format!("type band {}", percent_box(width, height, 0, band_start, width - 1, row - 1)));
            band_start = -1;
        }
        row = row + row_stride;
    }

    // Flat panels: tiles that read as one fill and differ from the whole image's average brightness.
    let tile_w = (width / PANEL_TILE_COLUMNS).max(1);
    let tile_h = (height / PANEL_TILE_ROWS).max(1);
    let mut panel_row = 0;
    while panel_row < PANEL_TILE_ROWS {
        let mut panel_column = 0;
        while panel_column < PANEL_TILE_COLUMNS {
            let x0 = panel_column * tile_w;
            let y0 = panel_row * tile_h;
            if x0 < width && y0 < height {
                let stats = tile_stats(rgba, width, height, x0, y0, tile_w, tile_h);
                let gap = difference_of(stats.mean - mean_luma);
                if gap >= PANEL_LUMA_GAP && stats.edges < 12 {
                    detail_lines.push(format!("panel {}", percent_box(width, height, x0, y0, (x0 + tile_w - 1).min(width - 1), (y0 + tile_h - 1).min(height - 1))));
                }
            }
            panel_column = panel_column + 1;
        }
        panel_row = panel_row + 1;
    }

    let alert_lines = alert_cluster_lines(rgba, width, height);
    if alert_lines.len() == 0usize {
        head_lines.push("no alert colours".to_string());
    } else {
        let keep_alerts = if alert_lines.len() < 3usize { alert_lines.len() } else { 3usize };
        for at in 0..keep_alerts {
            head_lines.push(alert_lines[at].to_string());
        }
    }

    // Budget rule: detail sections are appended in the order they were found until the allowance runs out,
    // so a busy screen loses its least informative panel notes rather than its geometry or its grid.
    let detail_budget_chars = DETAIL_TOKEN_CEILING * CHARS_PER_TOKEN;
    let mut used_detail_chars = 0usize;
    let mut kept_details: Vec<String> = vec![];
    for at in 0..detail_lines.len() {
        if kept_details.len() >= 6usize {
            continue;
        }
        if used_detail_chars + detail_lines[at].len() > detail_budget_chars {
            continue;
        }
        used_detail_chars = used_detail_chars + detail_lines[at].len();
        kept_details.push(detail_lines[at].to_string());
    }

    let mut lines: Vec<String> = vec![];
    for at in 0..head_lines.len() {
        if at < 2usize {
            lines.push(head_lines[at].to_string());
        }
    }
    for at in 0..kept_details.len() {
        lines.push(kept_details[at].to_string());
    }
    let alert_start = if head_lines.len() > 2usize { 2usize } else { head_lines.len() };
    for at in alert_start..head_lines.len() {
        lines.push(head_lines[at].to_string());
    }
    lines.push(format!("grid {}", braille_grid(rgba, width, height)));

    let mut report = "".to_string();
    for at in 0..lines.len() {
        if at == 0usize {
            report = lines[at].to_string();
        } else {
            report = format!("{}\n{}", report, lines[at]);
        }
    }
    report
}

#[cfg(test)]
mod guards {
    use super::{png_text_header, visual_x_ray, GRID_COLUMNS, GRID_ROWS, HEADER_LINE_CAP};

    // A hand-built chunk chain: the encoder in `pixel.rs` writes no metadata chunks of its own, and this fold
    // never re-checks CRCs (GDI+ already decided whether the file decodes), so a fixture can carry filler
    // checksums and still exercise the walk.
    fn png_chain_with_a_text_chunk(keyword: &[u8], value: &[u8]) -> Vec<u8> {
        let mut bytes: Vec<u8> = vec![0x89u8, 0x50u8, 0x4eu8, 0x47u8];
        bytes.extend([0u8, 0u8, 0u8, 13u8]);
        bytes.extend([0x49u8, 0x48u8, 0x44u8, 0x52u8]);
        for _at in 0..17 {
            bytes.push(0u8);
        }
        let mut payload: Vec<u8> = vec![];
        payload.extend(keyword);
        payload.push(0u8);
        payload.extend(value);
        let size = payload.len() as u32;
        bytes.extend([((size >> 24) as u8), ((size >> 16) as u8), ((size >> 8) as u8), (size as u8)]);
        bytes.extend([0x74u8, 0x65u8, 0x58u8, 0x74u8]);
        bytes.extend(payload);
        for _at in 0..4 {
            bytes.push(0u8);
        }
        bytes
    }

    // The grid is the last section of a report, so everything after its label is the picture itself - and
    // the picture carries its own row breaks, which a line-by-line scan would lose.
    fn grid_line_of(report: String) -> String {
        if report.contains("grid ") {
            let at = report.find("grid ").unwrap();
            return report[(at + 5usize)..].to_string();
        }
        "".to_string()
    }

    #[test]
    fn a_png_text_chunk_folds_into_one_compact_header_line() {
        let bytes = png_chain_with_a_text_chunk("comment".as_bytes(), "screen grab".as_bytes());
        let header = png_text_header(&bytes[..]);
        assert!(header.contains("comment=screen grab"), "the fold names the entry it found");
        assert!(!header.contains("\n"), "one metadata line stays one line");
    }

    #[test]
    fn a_long_png_text_entry_is_cut_to_one_capped_line() {
        let mut long_value = "".to_string();
        for _at in 0..300 {
            long_value.push('x');
        }
        let bytes = png_chain_with_a_text_chunk("comment".as_bytes(), long_value.as_bytes());
        let header = png_text_header(&bytes[..]);
        assert!(header.len() <= HEADER_LINE_CAP + 3usize, "the line stays inside its cap");
        assert!(header.ends_with("..."), "a cut line says it was cut");
    }

    #[test]
    fn a_file_that_is_not_a_png_answers_nothing_for_metadata() {
        let gif: [u8; 6] = [0x47u8, 0x49u8, 0x46u8, 0x38u8, 0x39u8, 0x61u8];
        assert_eq!(png_text_header(&gif[..]), "".to_string(), "only a png gets a metadata line");
    }

    #[test]
    fn an_all_dark_image_reads_as_a_dark_field_with_an_empty_grid() {
        let width = 40;
        let height = 28;
        let rgba: Vec<u8> = vec![0u8; (width * height) as usize * 4usize];
        let report = visual_x_ray(width, height, &rgba[..]);
        assert!(report.contains("dark field"), "a black screen is a dark field");
        assert!(report.contains("no alert colours"), "nothing on it is warning about anything");
        let grid = grid_line_of(report);
        assert_eq!(grid.split('\n').count(), GRID_ROWS as usize, "the grid keeps its row count");
        for line in grid.split('\n') {
            for cell in line.chars() {
                assert!(cell == '\u{2800}', "an empty screen has no edges to light up");
            }
        }
    }

    #[test]
    fn a_bright_band_across_the_middle_reports_a_type_band() {
        let width = 200;
        let height = 100;
        let mut rgba: Vec<u8> = vec![0u8; (width * height) as usize * 4usize];
        for row in 30..40 {
            for column in 0..width {
                let at = ((row as usize) * (width as usize) + (column as usize)) * 4usize;
                if column % 2 == 0 {
                    rgba[at] = 255u8;
                    rgba[at + 1usize] = 255u8;
                    rgba[at + 2usize] = 255u8;
                }
                rgba[at + 3usize] = 255u8;
            }
        }
        let report = visual_x_ray(width, height, &rgba[..]);
        assert!(report.contains("type band x0-100% y30-40%"), "the band lands where it was painted");
    }

    #[test]
    fn a_red_block_in_the_corner_names_an_alert_cluster() {
        let width = 200;
        let height = 100;
        let mut rgba: Vec<u8> = vec![0u8; (width * height) as usize * 4usize];
        for row in 0..25 {
            for column in 150..width {
                let at = ((row as usize) * (width as usize) + (column as usize)) * 4usize;
                rgba[at] = 255u8;
                rgba[at + 3usize] = 255u8;
            }
        }
        let report = visual_x_ray(width, height, &rgba[..]);
        assert!(report.contains("alert red x75-100% y0-30%"), "the warning is placed in screen percent");
    }

    #[test]
    fn the_braille_grid_is_forty_by_fourteen_within_the_braille_block() {
        let width = 120;
        let height = 90;
        let mut rgba: Vec<u8> = vec![];
        for row in 0..height {
            for column in 0..width {
                let bright = if (column + row) % 3 == 0 { 255u8 } else { 10u8 };
                rgba.push(bright);
                rgba.push(bright);
                rgba.push(bright);
                rgba.push(255u8);
            }
        }
        let grid = grid_line_of(visual_x_ray(width, height, &rgba[..]));
        let rows: Vec<&str> = grid.split('\n').collect();
        assert_eq!(rows.len(), GRID_ROWS as usize, "fourteen rows of picture");
        for line in rows {
            assert_eq!(line.chars().count(), GRID_COLUMNS as usize, "forty cells across");
            for cell in line.chars() {
                assert!(cell >= '\u{2800}' && cell <= '\u{28FF}', "every glyph stays inside the braille block");
            }
        }
    }
}
