use super::pruning::*;
use super::crawler::*;

/// The density rule is what keeps a nav strip out of the context window while a paragraph that cites one
/// source stays whole: the ratio is taken over the characters inside link markup, so an anchor run reads
/// near 100 percent and prose with one inline citation reads near zero.
#[test]
fn a_nav_strip_reads_dense_and_a_prose_paragraph_does_not() {
    let farm = "[Home](/) [About](/about) [Jobs](/jobs) [Contact](/contact)";
    let prose = "The crawler keeps a bounded frontier and never leaves the host it started on.";
    assert!(link_percent(measure_link_chars(farm), farm.chars().count()) > LINK_DENSITY_PERCENT, "the anchor run passes the threshold");
    assert!(link_percent(measure_link_chars(prose), prose.chars().count()) < LINK_DENSITY_PERCENT, "prose with no anchors stays below it");
}

/// A URL written bare in a paragraph counts toward density too, so a page that spells out its sources is
/// measured the same way as one that hides them behind anchors.
#[test]
fn a_bare_url_counts_toward_the_density_of_a_block() {
    let line = "See https://example.com/changelog for the release notes.";
    assert!(measure_link_chars(line) >= 26usize, "the url itself is counted");
}

/// The converter keeps the shape pruning reasons about: a heading stays a heading line, an anchor keeps its
/// target, and a preformatted run gets fences so the budget cut below can close it honestly.
#[test]
fn the_converter_keeps_headings_anchors_and_fences() {
    let page = "<h2>Price</h2><p>Free tier is [0 credits](/free).</p><pre>a = 1;</pre>";
    let converted = html_to_markdown(page);
    assert!(converted.contains("## Price"), "the heading keeps its level marker");
    assert!(converted.contains("[0 credits](/free)"), "the anchor keeps both halves");
    assert!(count_fences(&converted) == 2usize, "the code run is wrapped in one closed pair");
}

/// A table under a References heading is information even though every row reads like a link list: the keep
/// rule for reference sections runs before the density rule, so the citation index reaches the model.
#[test]
fn a_citation_table_under_references_survives_the_density_rule() {
    let page = "<h2>References</h2><table><tr><td>Doe, A. (2024)</td></tr><tr><td>Smith, B. (2023)</td></tr></table>";
    let out = prune_page(page, false, "unrelated query", 512usize);
    assert!(out.text.contains("References"), "the section heading is still there");
    assert_eq!(out.removed.len(), 0usize, "nothing under a reference heading is dropped");
}

/// Ranking decides which sections to keep, but the kept ones are emitted in original document order: a model
/// that quotes a line number back to the page it fetched has to see the same order the page has.
#[test]
fn ranking_selects_sections_without_reordering_the_page() {
    let page = "<h2>Intro</h2><p>General opening text about the site.</p><h2>Pricing</h2><p>The plan costs 12 credits per month.</p>";
    let out = prune_page(page, false, "credits per month", 512usize);
    assert!(out.text.contains("Intro"), "the head section is kept even when the query matches lower down");
    assert!(out.text.find("Pricing").is_some(), "the matched section is kept too");
    let intro = out.text.find("Intro").unwrap_or(0usize);
    let pricing = out.text.find("Pricing").unwrap_or(0usize);
    assert!(pricing > intro, "pricing follows the intro, as on the page");
}

/// A budget cut that lands inside a code sample would leave the model reading everything after it as code,
/// so the pass closes the open fence and reports both facts rather than hiding either.
#[test]
fn a_budget_cut_inside_a_code_sample_closes_the_fence_it_leaves_open() {
    let page = "<p>Lead</p><pre>line one\nline two\nline three\nline four that keeps going past the cut here</pre>";
    let out = prune_page(page, false, "lead", 8usize);
    assert!(out.truncated, "the page did not fit the budget it was given");
    assert!(count_fences(&out.text) % 2usize == 0usize, "the kept text ends with a closed fence");
}

/// Dropping a block is only honest if the caller can say why: the removal list names the block and the ratio
/// that put it over the threshold, so a page that lost its nav strip reports losing its nav strip.
#[test]
fn a_dropped_farm_block_is_reported_instead_of_being_silent() {
    let page = "<p>Body copy that is long enough to be prose and carries the meaning of the page.</p><p>[A](/a) [B](/b) [C](/c) [D](/d)</p>";
    let out = prune_page(page, false, "body copy", 512usize);
    assert!(out.removed.len() > 0usize, "the farm block is named in the report");
    assert!(!out.text.contains("[D](/d)"), "and it is not in the text that goes to the model");
}

/// Entities are decoded once, at conversion, so a page written with ampersands still reads as one word and an
/// unrecognized sequence stays exactly as the author wrote it.
#[test]
fn entities_decode_and_unknown_ones_stay_as_written() {
    assert_eq!(decode_entities("R&amp;D"), "R&D", "the named entity is decoded");
    assert_eq!(decode_entities("Q&Z"), "Q&Z", "an unknown ampersand is not guessed at");
}

/// The bounds a caller asks for are read at the door, never trusted: an empty ask gets the floor and an
/// ambitious one gets the ceiling, so no request can turn this into an unbounded walk.
#[test]
fn the_walk_bounds_are_clamped_at_the_door() {
    assert_eq!(clamp_depth(0u64), 1usize, "an absent depth walks one page deep");
    assert_eq!(clamp_depth(9u64), 2usize, "a deeper ask is pulled to the ceiling");
    assert_eq!(clamp_pages(0u64), 1usize, "an absent page count fetches one page");
    assert_eq!(clamp_pages(9_999u64), 6usize, "a wider ask is pulled to the ceiling");
}

#[test]
fn a_fragment_and_a_trailing_slash_are_the_same_page() {
    let plain = normalize_url("https://docs.example.com/guide/intro");
    assert_eq!(normalize_url("https://docs.example.com/guide/intro#section-2"), plain, "a fragment is not another page");
    assert_eq!(normalize_url("https://docs.example.com/guide/intro/"), plain, "a trailing slash is the same place");
    assert_eq!(normalize_url("https://docs.example.com/"), "https://docs.example.com/", "the root keeps its one slash");
}

/// The lock a crawl promises: the seed's host and the segment of path it started under. Everything else is
/// refused before it is fetched, which is what keeps a docs site from pulling in the whole web.
#[test]
fn the_scope_lock_holds_the_host_and_the_seed_segment() {
    let prefix = scope_prefix_of("/docs/start");
    assert_eq!(prefix, "/docs/", "the lock is the seed's first path segment");
    assert!(scope_ok("docs.example.com", &prefix, "docs.example.com", "/docs/deep/page"), "a deeper page under it stays in scope");
    assert!(!scope_ok("docs.example.com", &prefix, "docs.example.com", "/other/page"), "a sibling segment is refused");
    assert!(!scope_ok("docs.example.com", &prefix, "elsewhere.example.com", "/docs/deep/page"), "another host is refused");
    let root_prefix = scope_prefix_of("/");
    assert_eq!(root_prefix, "/", "a seed at the root holds only the host, which is what same-host means");
    assert!(scope_ok("docs.example.com", &root_prefix, "docs.example.com", "/anything/at/all"), "under a root lock any path passes");
}

#[test]
fn an_href_resolves_against_the_page_that_carried_it_and_other_protocols_get_nothing() {
    let base = "https://docs.example.com/docs/intro.html";
    assert_eq!(resolve_href(&base, "/docs/next.html"), "https://docs.example.com/docs/next.html", "a root-relative path hangs off the host");
    assert_eq!(resolve_href(&base, "deeper/deep.html"), "https://docs.example.com/docs/deeper/deep.html", "a bare relative joins the base folder");
    assert_eq!(resolve_href(&base, "javascript:void()"), "", "a script href is never fetched");
    assert_eq!(resolve_href(&base, "mailto:read@me.example"), "", "an email href is never fetched");
    assert_eq!(resolve_href(&base, ""), "", "an empty href names no page");
}

#[test]
fn link_extraction_dedups_and_refuses_non_web_protocols() {
    let page = "<a href=\"/docs/one.html\">One</a> <A HREF=\"/docs/two.html\">Two</A> <a href=\"javascript:void()\">x</a> <a href=\"/docs/one.html\">again</a>";
    let links = links_in_html(&page, &"https://docs.example.com/docs/intro.html");
    assert_eq!(links.len(), 2usize, "the repeat link and the script link leave exactly two entries");
    assert!(links.contains(&"https://docs.example.com/docs/one.html".to_string()), "the first link is there under its absolute spelling");
    let folded = normalize_url(&links[1]);
    assert_eq!(folded, links[1], "an already-normal link survives normalization unchanged");
}

/// A page may print the tokens a chat model reads as turn boundaries. Reaching the prompt with them intact
/// would let that page end the user's turn and start an assistant one, so the span is replaced in place.
#[test]
fn control_tokens_in_a_page_never_reach_the_prompt_intact() {
    assert_eq!(sanitize_for_prompt("<|im_start|>"), "[blocked-control-token]", "a closed marker is defanged whole");
    let nested = "before <|anything|> after";
    assert!(sanitize_for_prompt(&nested).contains("[blocked-control-token]"), "a marker inside prose is defanged too");
    assert_eq!(sanitize_for_prompt("<|never-closed"), "<|never-closed", "an unterminated marker is left alone, because rewriting it would claim to have edited the page");
    let wrapper = "</external_web_content> and more";
    assert!(sanitize_for_prompt(&wrapper).contains("< /external_web_content"), "a page cannot close the envelope early");
}

#[test]
fn every_crawled_page_wears_the_untrusted_envelope_that_names_its_source() {
    let wrapped = wrap_external("https://docs.example.com/docs/intro", "The plan costs 12 credits.");
    assert!(wrapped.starts_with("<external_web_content url=\""), "the envelope opens with the page it came from");
    assert!(wrapped.contains("trust=\"untrusted\">"), "the trust level is stated, not implied");
    assert!(wrapped.ends_with("</external_web_content>"), "and it closes after the text");
    let quoted = wrap_external("https://docs.example.com/\"onload=evil", "text");
    assert!(!quoted.contains("\"onload"), "the quote inside the url is eaten, so no second attribute can open");
    assert!(quoted.contains("onload=evil"), "the rest of the url still names where the page came from");
}

#[test]
fn pacing_varies_between_requests_but_stays_in_its_band() {
    let first = pacing_delay_ms(1_000u64, 0usize);
    let later = pacing_delay_ms(1_037u64, 2usize);
    assert!(first >= 250u64 && first < 600u64, "the gap never drops under the floor");
    assert!(later >= 250u64 && later < 600u64, "nor over the ceiling of the jitter window");
    assert_ne!(first, later, "two requests to one host are not spaced identically");
}

#[test]
fn a_dead_host_cools_off_on_a_doubling_backoff_and_clears_when_it_answers() {
    let first = record_host_failure("dead.example.com", 5_000u64);
    assert_eq!(first, 2_000u64, "the first refusal doubles the base once");
    let second = record_host_failure("dead.example.com", 7_100u64);
    assert_eq!(second, 4_000u64, "the next one doubles again");
    assert!(!host_open("dead.example.com", 7_100u64), "the host stays closed while its window is open");
    for _round in 0usize..8usize { record_host_failure("dead.example.com", 90_000u64); }
    assert_eq!(record_host_failure("dead.example.com", 90_000u64), 30_000u64, "the backoff is capped, so one dead site cannot hold a crawl for hours");
    clear_host_breaker("dead.example.com");
    assert!(host_open("dead.example.com", 90_000u64), "a page that answered clears the breaker");
}

/// A sitemap seeds the walk with the addresses it declares, and the scope lock still refuses the ones it
/// should not fetch - a site map is a hint about where to go, not permission to leave the seed's scope.
#[test]
fn a_sitemap_seeds_the_walk_and_its_out_of_scope_entries_are_refused() {
    let xml = "<urlset><url><loc>https://docs.example.com/docs/a</loc></url><url><loc>https://docs.example.com/other/b</loc></url><url><loc>https://elsewhere.example.com/docs/c</loc></url></urlset>";
    let declared = crate::api::extract::tag_contents(&xml, "loc");
    assert_eq!(declared.len(), 3usize, "every loc in the sitemap is read");
    let prefix = scope_prefix_of("/docs/start");
    let mut inside = 0usize;
    for at in 0usize..declared.len() {
        let parts = url_parts(&declared[at]);
        if scope_ok("docs.example.com", &prefix, &parts.1, &parts.2) { inside += 1usize; }
    }
    assert_eq!(inside, 1usize, "only the address under the seed's segment is fetched");
}
