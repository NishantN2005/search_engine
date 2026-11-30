import argparse
import hashlib
import heapq
import json
import os
import sys
import time
from array import array
from collections import Counter, defaultdict
from urllib.parse import urldefrag

from html_parser import MAX_PAGE_CHARS, parse_page

# Memory limits. The in-memory index is written to a partial index file on disk
# whenever EITHER limit is reached, so memory use doesn't depend on page sizes.
DEFAULT_BATCH_SIZE = 10_000      # at most this many documents per partial index
DEFAULT_MAX_POSTINGS = 100_000   # at most this many postings held in memory
LARGE_FILE_BYTES = 4_000_000     # bigger JSON files are read only partially (see read_page)
SIMHASH_MAX_DIST = 3         # fingerprints differing in <= 3 of 64 bits are near-duplicates
SIMHASH_MIN_TOKENS = 50      # simhash is unreliable on very short pages


# Duplicate detection
#
# Memory note: the duplicate checks must remember every page seen so far (55,000+),
# so they store 64-bit numbers instead of strings: a hash instead of each URL and
# checksum, and the doc_id instead of the original page's URL. Two different
# strings get the same 64-bit hash with probability ~1 in 10^10 for this many
# pages, so this changes no decisions while using about half the memory.

def hash64(text):
    """First 64 bits of the MD5 of a string, as an int."""
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], "big")


def page_checksum(tokens):
    """Checksum of the page's words (64-bit MD5). Same words = same checksum."""
    return hash64(" ".join(tokens))


def word_hash(word):
    """Turn a word into a 64-bit number (same word = same number)."""
    word_bytes = word.encode("utf-8")
    digest = hashlib.md5(word_bytes).digest()
    first_8_bytes = digest[:8]   # 8 bytes = 64 bits
    return int.from_bytes(first_8_bytes, "big")


def simhash(tf):
    """64-bit fingerprint. Similar pages get similar fingerprints."""
    votes = [0] * 64

    # Each distinct word votes once on every bit: + if its bit is 1, - if it is 0.
    # Votes are NOT weighted by term frequency: we keep stop words, so with tf
    # weights "the"/"of"/"and" decide every bit and unrelated long pages end up
    # with nearly identical fingerprints (false near-duplicates).
    for word in tf:
        h = word_hash(word)
        for i in range(64):
            bit_is_one = (h >> i) & 1
            if bit_is_one:
                votes[i] += 1
            else:
                votes[i] -= 1

    # Bits with more + votes become 1.
    fingerprint = 0
    for i in range(64):
        if votes[i] > 0:
            fingerprint = fingerprint | (1 << i)
    return fingerprint


def bits_different(fp1, fp2):
    """How many of the 64 bits differ between two fingerprints."""
    differing = fp1 ^ fp2   # 1 where bits differ
    return differing.bit_count()


def find_near_duplicate(fp, fingerprints, fingerprint_doc_ids):
    """doc_id of a kept page whose fingerprint is within 3 bits of fp, or None.

    fingerprints[i] is the SimHash of kept page fingerprint_doc_ids[i]; both are
    compact arrays of numbers. Pages are checked in the order they were kept."""
    for i, other_fp in enumerate(fingerprints):
        if bits_different(fp, other_fp) <= SIMHASH_MAX_DIST:
            return fingerprint_doc_ids[i]
    return None



# Corpus traversal
def _decode_json_string_prefix(raw):
    """Decode the start of a JSON string whose end was cut off (may end mid-escape)."""
    for cut in range(0, 7):   # an escape like \u00e9 is at most 6 characters long
        try:
            return json.loads('"' + raw[:len(raw) - cut] + '"')
        except json.JSONDecodeError:
            continue
    return ""


def read_page(path):
    """Return (url, content) of one JSON page file.

    A few files in the corpus are huge data dumps (up to ~90 MB). Loading them
    whole would use hundreds of MB of memory, so for files over LARGE_FILE_BYTES
    we read only the beginning: every file starts with {"url": "...", "content": "...,
    so the URL and the first MAX_PAGE_CHARS characters of the content can be
    decoded from that prefix. (parse_page() only looks at that much content anyway.)
    """
    if os.path.getsize(path) <= LARGE_FILE_BYTES:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            page = json.load(f)
        return page.get("url", ""), page.get("content", "") or ""

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        head = f.read(2 * MAX_PAGE_CHARS)   # escapes (\" \n \u...) take extra characters
    decoder = json.JSONDecoder()
    url_key = head.index('"url"')
    url, _ = decoder.raw_decode(head, head.index('"', url_key + len('"url"') + 1))
    content_key = head.index('"content"')
    start = head.index('"', content_key + len('"content"') + 1) + 1
    content = _decode_json_string_prefix(head[start:])
    return url, content[:MAX_PAGE_CHARS]


def iter_corpus(corpus_dir):
    """Yield (url, html) for every JSON page, in a deterministic order."""
    for domain in sorted(os.listdir(corpus_dir)):
        domain_dir = os.path.join(corpus_dir, domain)
        if not os.path.isdir(domain_dir):
            continue
        for name in sorted(os.listdir(domain_dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(domain_dir, name)
            try:
                url, content = read_page(path)
            except (OSError, ValueError) as e:   # ValueError covers JSONDecodeError
                print(f"  skipping unreadable file {path}: {e}", file=sys.stderr)
                continue
            yield urldefrag(url).url, content   # ignore #fragments


# Partial index I/O
def format_postings(postings):
    """Flat array [doc_id, tf, imp, title, doc_id, tf, imp, title, ...]
    -> 'doc_id,tf,imp,title;doc_id,tf,imp,title'

    tf    = occurrences anywhere in the page
    imp   = occurrences inside title/h1/h2/h3/b/strong
    title = occurrences inside <title>
    """
    values = iter(postings)
    return ";".join(f"{d},{tf},{imp},{title}"
                    for d, tf, imp, title in zip(values, values, values, values))


def write_partial(index, path):
    """Offload an in-memory index to disk, sorted by term."""
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(index):
            f.write(f"{term}\t{format_postings(index[term])}\n")


def read_partial(path, partial_no):
    """Stream (term, partial_no, postings_str) from a partial index file."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            term, postings = line.rstrip("\n").split("\t", 1)
            yield term, partial_no, postings


def merge_partials(partial_paths, index_path, offsets_path):
    """
    K-way merge sorted partial indexes into one index file.

    Documents get increasing ids and partials are written in order, so for a
    given term, concatenating its postings in partial order keeps the final
    postings list sorted by doc_id. heapq.merge breaks ties on term by partial
    number, which gives exactly that order.

    Returns the number of unique terms.
    """
    streams = [read_partial(p, i) for i, p in enumerate(partial_paths)]
    unique_terms = 0

    # Binary mode so f.tell() gives true byte offsets for later seek() calls.
    with open(index_path, "wb") as idx, open(offsets_path, "w", encoding="utf-8") as offs:

        def flush(term, chunks):
            postings = ";".join(chunks)
            df = postings.count(";") + 1
            offs.write(f"{term}\t{idx.tell()}\n")
            idx.write(f"{term}\t{df}\t{postings}\n".encode("utf-8"))

        current_term, chunks = None, []
        for term, _, postings in heapq.merge(*streams):
            if term != current_term:
                if current_term is not None:
                    flush(current_term, chunks)
                    unique_terms += 1
                current_term, chunks = term, []
            chunks.append(postings)
        if current_term is not None:
            flush(current_term, chunks)
            unique_terms += 1

    return unique_terms

# Main build
def new_index():
    """term -> postings stored as a flat array of unsigned ints:
    doc_id, tf, imp_tf, title_tf, doc_id, tf, ... (4 numbers per posting).
    An array uses ~16 bytes per posting, vs ~100+ bytes for a list of tuples."""
    return defaultdict(lambda: array("I"))


def build_index(corpus_dir, out_dir, batch_size, max_postings=DEFAULT_MAX_POSTINGS):
    start = time.time()
    partial_dir = os.path.join(out_dir, "partials")
    os.makedirs(partial_dir, exist_ok=True)

    index = new_index()
    postings_in_memory = 0     # postings currently held in `index`
    docs_in_batch = 0          # documents added to `index` since the last offload
    truncated = 0              # pages longer than MAX_PAGE_CHARS (only the start is indexed)
    partial_paths = []
    doc_id = 0

    def offload():
        """Write the in-memory index to a partial file on disk, then clear it."""
        nonlocal index, postings_in_memory, docs_in_batch
        path = os.path.join(partial_dir, f"partial_{len(partial_paths):03d}.txt")
        write_partial(index, path)
        partial_paths.append(path)
        print(f"  offloaded partial index #{len(partial_paths)} "
              f"({len(index):,} terms, {postings_in_memory:,} postings) after {doc_id:,} docs "
              f"[{time.time() - start:.0f}s]")
        index = new_index()
        postings_in_memory = 0
        docs_in_batch = 0

    seen_urls = set()                  # hash64(url) of every page seen
    checksums = {}                     # page_checksum -> doc_id of the kept page
    fingerprints = array("Q")          # SimHash of each kept page (64-bit unsigned)...
    fingerprint_doc_ids = array("I")   # ...and that page's doc_id
    dups = Counter()                   # "url" / "exact" / "near" -> pages skipped

    # duplicates.txt lines: "exact|near <TAB> doc_id of the kept original <TAB> skipped URL"
    # (docs.txt maps that doc_id to the original's URL)
    with open(os.path.join(out_dir, "docs.txt"), "w", encoding="utf-8") as docs, \
         open(os.path.join(out_dir, "duplicates.txt"), "w", encoding="utf-8") as dup_log:
        for url, html in iter_corpus(corpus_dir):
            # Duplicates are skipped before getting a doc_id, so ids stay contiguous.
            url_key = hash64(url)
            if url_key in seen_urls:
                dups["url"] += 1
                continue
            seen_urls.add(url_key)

            if len(html) >= MAX_PAGE_CHARS:
                truncated += 1
            all_tokens, important_tokens, title_tokens = parse_page(html)
            tf = Counter(all_tokens)

            # Exact duplicate?
            checksum = page_checksum(all_tokens)
            if checksum in checksums:
                original = checksums[checksum]
                dups["exact"] += 1
                dup_log.write(f"exact\t{original}\t{url}\n")
                continue

            # Near duplicate?
            fp = None
            if len(all_tokens) >= SIMHASH_MIN_TOKENS:
                fp = simhash(tf)
                original = find_near_duplicate(fp, fingerprints, fingerprint_doc_ids)
                if original is not None:
                    dups["near"] += 1
                    dup_log.write(f"near\t{original}\t{url}\n")
                    continue

            # new page: remember it
            checksums[checksum] = doc_id
            if fp is not None:
                fingerprints.append(fp)
                fingerprint_doc_ids.append(doc_id)

            imp = Counter(important_tokens)
            title = Counter(title_tokens)

            for term, count in tf.items():
                index[term].extend((doc_id, count, imp.get(term, 0), title.get(term, 0)))
            postings_in_memory += len(tf)

            docs.write(f"{doc_id}\t{url}\t{len(all_tokens)}\n")
            doc_id += 1
            docs_in_batch += 1

            if docs_in_batch >= batch_size or postings_in_memory >= max_postings:
                offload()

    if index:
        offload()

    print(f"Merging {len(partial_paths)} partial indexes ...")
    index_path = os.path.join(out_dir, "index.txt")
    offsets_path = os.path.join(out_dir, "term_offsets.txt")
    unique_terms = merge_partials(partial_paths, index_path, offsets_path)

    kb = lambda p: os.path.getsize(p) / 1024
    stats = {
        "num_documents": doc_id,
        "num_unique_tokens": unique_terms,
        "url_duplicates_skipped": dups["url"],
        "exact_duplicates_skipped": dups["exact"],
        "near_duplicates_skipped": dups["near"],
        "pages_truncated": truncated,
        "num_partial_indexes": len(partial_paths),
        "index_size_kb": round(kb(index_path), 1),
        "term_offsets_size_kb": round(kb(offsets_path), 1),
        "docs_table_size_kb": round(kb(os.path.join(out_dir, "docs.txt")), 1),
        "partial_indexes_total_kb": round(sum(kb(p) for p in partial_paths), 1),
        "build_seconds": round(time.time() - start, 1),
    }
    stats["total_index_on_disk_kb"] = round(
        stats["index_size_kb"] + stats["term_offsets_size_kb"] + stats["docs_table_size_kb"], 1)

    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser(description="Build the inverted index.")
    ap.add_argument("corpus_dir", help="path to the extracted DEV folder")
    ap.add_argument("--out", default="index_data", help="output directory")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                    help="max documents per partial index (default 10000)")
    ap.add_argument("--max-postings", type=int, default=DEFAULT_MAX_POSTINGS,
                    help="max postings held in memory before offloading (default 100000)")
    args = ap.parse_args()
    build_index(args.corpus_dir, args.out, args.batch_size, args.max_postings)


if __name__ == "__main__":
    main()



