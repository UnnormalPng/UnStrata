//! Shared URL and bounded I/O guards for outbound downloads and manifest reads.
//! Built on std + reqwest 0.12 (no extra crates, Rust 1.78 compatible).

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// A validated public HTTPS URL with no userinfo and no loopback/private/link-local host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SafeUrl(String);

impl SafeUrl {
    pub(crate) fn parse_https(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(String::from("URL is empty"));
        }
        if trimmed.chars().any(|c| c.is_control()) {
            return Err(String::from("URL contains control characters"));
        }
        let parsed = reqwest::Url::parse(trimmed).map_err(|e| format!("invalid URL: {e}"))?;
        if parsed.scheme() != "https" {
            return Err(format!("only https URLs are allowed (got '{}')", parsed.scheme()));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(String::from("URL credentials (userinfo) are not allowed"));
        }
        let host = parsed.host_str().ok_or_else(|| String::from("URL has no host"))?;
        if is_forbidden_host(host) {
            return Err(format!("URL host is not allowed: {host}"));
        }
        Ok(Self(parsed.to_string()))
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn https_redirect_policy(max_hops: usize) -> reqwest::redirect::Policy {
        reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= max_hops {
                return attempt.error(format!("too many redirects (limit {max_hops})"));
            }
            if let Err(err) = SafeUrl::parse_https(attempt.url().as_str()) {
                return attempt.error(format!("redirect refused: {err}"));
            }
            attempt.follow()
        })
    }
}

fn is_forbidden_host(host: &str) -> bool {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let lower = bare.trim_end_matches('.').to_ascii_lowercase();
    if lower.is_empty() || lower == "localhost" || lower.ends_with(".localhost") {
        return true;
    }
    match lower.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => is_forbidden_ipv4(v4),
        Ok(IpAddr::V6(v6)) => is_forbidden_ipv6(v6),
        Err(_) => false,
    }
}

fn is_forbidden_ipv4(ip: Ipv4Addr) -> bool {
    let oct = ip.octets();
    let is_this_net = oct[0] == 0;
    let is_cgnat = oct[0] == 100 && (oct[1] & 0xc0) == 64;
    let is_ietf_proto = oct[0] == 192 && oct[1] == 0 && oct[2] == 0;
    let is_benchmark = oct[0] == 198 && (oct[1] == 18 || oct[1] == 19);
    ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || is_this_net
        || is_cgnat
        || is_ietf_proto
        || is_benchmark
}

fn is_forbidden_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_unspecified() || ip.is_loopback() || ip.is_multicast() {
        return true;
    }
    if let Some(v4) = ip.to_ipv4() {
        return is_forbidden_ipv4(v4);
    }
    let seg0 = ip.segments()[0];
    let is_unique_local = (seg0 & 0xfe00) == 0xfc00;
    let is_link_local = (seg0 & 0xffc0) == 0xfe80;
    is_unique_local || is_link_local
}

pub(crate) mod bounded_io {
    use super::*;

    /// Read at most `max_bytes` into memory; fail if the stream yields even one byte more.
    pub(crate) fn read_to_vec_capped<R: Read>(mut reader: R, max_bytes: u64) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take(max_bytes.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        if (buf.len() as u64) > max_bytes {
            return Err(format!("response exceeded limit of {max_bytes} bytes"));
        }
        Ok(buf)
    }

    /// Stream from `reader` into `writer` with one reused 64 KiB buffer, enforcing `max_bytes`
    /// and computing lowercase SHA-256 on the fly.
    pub(crate) fn copy_capped_and_sha256<R: Read, W: Write, F: FnMut(u64)>(
        reader: &mut R,
        writer: &mut W,
        max_bytes: u64,
        mut on_progress: F,
    ) -> Result<(u64, String), String> {
        let mut buf = vec![0u8; 64 * 1024];
        let mut hasher = crate::engine::moe_plan::Sha256Stream::new();
        let mut total = 0u64;
        loop {
            let n = match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("stream read failed: {e}")),
            };
            total = total
                .checked_add(n as u64)
                .ok_or_else(|| String::from("stream size overflow"))?;
            if total > max_bytes {
                return Err(format!("download exceeded limit of {max_bytes} bytes"));
            }
            writer
                .write_all(&buf[..n])
                .map_err(|e| format!("write failed: {e}"))?;
            hasher.update(&buf[..n]);
            on_progress(total);
        }
        Ok((total, hasher.finish_hex()))
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum ReadCapError {
        TooLarge(u64),
        Transport(String),
    }

    pub(crate) fn append_capped(buf: &mut Vec<u8>, chunk: &[u8], max_bytes: u64) -> Result<(), ReadCapError> {
        let next = (buf.len() as u64)
            .checked_add(chunk.len() as u64)
            .ok_or(ReadCapError::TooLarge(max_bytes))?;
        if next > max_bytes {
            return Err(ReadCapError::TooLarge(max_bytes));
        }
        buf.extend_from_slice(chunk);
        Ok(())
    }

    pub(crate) fn append_prefix_capped(buf: &mut Vec<u8>, chunk: &[u8], max_bytes: u64) -> bool {
        let cur = buf.len() as u64;
        if cur >= max_bytes {
            return false;
        }
        let room = (max_bytes - cur).min(chunk.len() as u64) as usize;
        buf.extend_from_slice(&chunk[..room]);
        (buf.len() as u64) < max_bytes
    }

    /// Read an async reqwest response body into memory, enforcing `max_bytes` before growth.
    pub(crate) async fn read_response_capped(
        mut response: reqwest::Response,
        max_bytes: u64,
    ) -> Result<Vec<u8>, ReadCapError> {
        if let Some(len) = response.content_length() {
            if len > max_bytes {
                return Err(ReadCapError::TooLarge(max_bytes));
            }
        }
        let mut buf = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| ReadCapError::Transport(format!("stream read failed: {e}")))?
        {
            append_capped(&mut buf, &chunk, max_bytes)?;
        }
        Ok(buf)
    }

    /// Read at most `max_bytes` from an async reqwest response, stopping as soon as the cap is met.
    pub(crate) async fn read_response_prefix_capped(
        mut response: reqwest::Response,
        max_bytes: u64,
    ) -> Result<Vec<u8>, String> {
        let mut buf = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| format!("stream read failed: {e}"))?
        {
            if !append_prefix_capped(&mut buf, &chunk, max_bytes) {
                break;
            }
        }
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_url_accepts_public_https_and_rejects_downgrades_and_internal_hosts() {
        assert!(SafeUrl::parse_https("https://raw.githubusercontent.com/UnnormalPng/UnStrata/main/update-manifest.json").is_ok());
        assert!(SafeUrl::parse_https("https://github.com/BurntSushi/ripgrep/releases/download/15.0.0/ripgrep-15.0.0-x86_64-pc-windows-msvc.zip").is_ok());

        for bad in [
            "",
            "http://example.com/a",
            "file:///C:/Windows/win.ini",
            "https://user:pass@example.com/a",
            "https://localhost/a",
            "https://api.localhost./a",
            "https://127.0.0.1/a",
            "https://127.0.0.1./a",
            "https://[::1]/a",
            "https://[::ffff:127.0.0.1]/a",
            "https://[::127.0.0.1]/a",
            "https://10.0.0.1/a",
            "https://172.16.5.4/a",
            "https://192.168.1.10/a",
            "https://169.254.169.254/latest/meta-data",
            "https://100.64.0.1/a",
            "https://0.0.0.0/a",
            "https://[fe80::1]/a",
            "https://[fd12:3456::1]/a",
            "https://example.com/\nfoo",
        ] {
            assert!(SafeUrl::parse_https(bad).is_err(), "expected refusal for {bad:?}");
        }
    }

    #[test]
    fn bounded_io_enforces_exact_caps_and_hashes_streaming() {
        let data = b"hello world";
        let ok = bounded_io::read_to_vec_capped(&data[..], 11).expect("exact fit");
        assert_eq!(ok, data);
        assert!(bounded_io::read_to_vec_capped(&data[..], 10).is_err(), "one byte over fails");

        let mut sink = Vec::new();
        let mut last = 0u64;
        let (count, sha) = bounded_io::copy_capped_and_sha256(&mut &data[..], &mut sink, 11, |n| last = n)
            .expect("streaming copy fits");
        assert_eq!(count, 11);
        assert_eq!(last, 11);
        assert_eq!(sink, data);
        assert_eq!(sha, crate::engine::moe_plan::sha256_hex(data));

        let mut sink2 = Vec::new();
        assert!(bounded_io::copy_capped_and_sha256(&mut &data[..], &mut sink2, 5, |_| {}).is_err());
    }

    #[test]
    fn bounded_io_chunk_helpers_enforce_exact_and_prefix_caps() {
        let mut exact = Vec::new();
        assert!(bounded_io::append_capped(&mut exact, b"abc", 5).is_ok());
        assert!(bounded_io::append_capped(&mut exact, b"de", 5).is_ok());
        assert_eq!(exact, b"abcde");
        assert_eq!(
            bounded_io::append_capped(&mut exact, b"f", 5),
            Err(bounded_io::ReadCapError::TooLarge(5))
        );

        let mut prefix = Vec::new();
        assert!(bounded_io::append_prefix_capped(&mut prefix, b"abc", 5));
        assert!(!bounded_io::append_prefix_capped(&mut prefix, b"defg", 5));
        assert_eq!(prefix, b"abcde");
    }
}