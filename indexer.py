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

DEFAULT_BATCH_SIZE = 10_000      
DEFAULT_MAX_POSTINGS = 100_000   
LARGE_FILE_BYTES = 4_000_000     
SIMHASH_MAX_DIST = 3             
SIMHASH_MIN_TOKENS = 50          

#Turn any text into a 64-bit number 
def hash64(text):
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], "big")


#One hash for the whole page's tokens-identical pages get identical checksums
def page_checksum(tokens):
    return hash64(" ".join(tokens))

def word_hash(word):
    word_bytes = word.encode("utf-8")
    digest = hashlib.md5(word_bytes).digest()
    first_8_bytes = digest[:8]   # 8 bytes = 64 bits
    return int.from_bytes(first_8_bytes, "big")


#Build a 64-bit fingerprint where similar pages end up with similar bits. Every word votes on each bit
def simhash(tf):
    votes = [0] * 64
    for word in tf:
        h = word_hash(word)
        for i in range(64):
            bit_is_one = (h >> i) & 1
            if bit_is_one:
                votes[i] += 1
            else:
                votes[i] -= 1
    fingerprint = 0
    for i in range(64):
        if votes[i] > 0:
            fingerprint = fingerprint | (1 << i)
    return fingerprint

#Count how many bits two fingerprints disagree on (fewer = more similar pages).
def bits_different(fp1, fp2):
    differing = fp1 ^ fp2   # 1 where bits differ
    return differing.bit_count()

#Compare a new page's fingerprint against every page we've kept so far
def find_near_duplicate(fp, fingerprints, fingerprint_doc_ids):
    for i, other_fp in enumerate(fingerprints):
        if bits_different(fp, other_fp) <= SIMHASH_MAX_DIST:
            return fingerprint_doc_ids[i]
    return None

#Decode a JSON string that got cut off mid-way
def _decode_json_string_prefix(raw):
    for cut in range(0, 7):
        try:
            return json.loads('"' + raw[:len(raw) - cut] + '"')
        except json.JSONDecodeError:
            continue
    return ""

# Read one page's url and content. Normal files are parsed as JSON
def read_page(path):
    if os.path.getsize(path) <= LARGE_FILE_BYTES:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            page = json.load(f)
        return page.get("url", ""), page.get("content", "") or ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        head = f.read(2 * MAX_PAGE_CHARS)  
    decoder = json.JSONDecoder()
    url_key = head.index('"url"')
    url, _ = decoder.raw_decode(head, head.index('"', url_key + len('"url"') + 1))
    content_key = head.index('"content"')
    start = head.index('"', content_key + len('"content"') + 1) + 1
    content = _decode_json_string_prefix(head[start:])
    return url, content[:MAX_PAGE_CHARS]


# Walk every domain folder and hand back (url, content) for each page, in a fixed order.
def iter_corpus(corpus_dir):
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
            except (OSError, ValueError) as e:   
                print(f"  skipping unreadable file {path}: {e}", file=sys.stderr)
                continue
            yield urldefrag(url).url, content   

# Turn a flat list of numbers into "doc,tf,important,title;doc,tf,important,title;..."
def format_postings(postings):
    values = iter(postings)
    return ";".join(f"{d},{tf},{imp},{title}"
                    for d, tf, imp, title in zip(values, values, values, values))

#Save the in-memory index to disk, one term per line, sorted so it can be merged later.
def write_partial(index, path):
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(index):
            f.write(f"{term}\t{format_postings(index[term])}\n")

#Read a partial index back one line at a time 
def read_partial(path, partial_no):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            term, postings = line.rstrip("\n").split("\t", 1)
            yield term, partial_no, postings


#Merge all the sorted partial indexes into one final index, streaming through them
def merge_partials(partial_paths, index_path, offsets_path):
    streams = [read_partial(p, i) for i, p in enumerate(partial_paths)]
    unique_terms = 0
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

#empty in-memory index
def new_index():
    return defaultdict(lambda: array("I"))

#main indexing loop: read pages, skip duplicates, add postings, offload to disk when memory fills up, then merge everything and save stats
def build_index(corpus_dir, out_dir, batch_size, max_postings=DEFAULT_MAX_POSTINGS):
    start = time.time()
    partial_dir = os.path.join(out_dir, "partials")
    os.makedirs(partial_dir, exist_ok=True)

    index = new_index()
    postings_in_memory = 0     
    docs_in_batch = 0         
    truncated = 0              
    partial_paths = []
    doc_id = 0

    #Dumping the current in-memory index to a partial file and start a new one.
    def offload():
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

    #duplicate detection for hashes and fingerprints
    seen_urls = set()                  
    checksums = {}                     
    fingerprints = array("Q")          
    fingerprint_doc_ids = array("I")   
    dups = Counter()                   
    with open(os.path.join(out_dir, "docs.txt"), "w", encoding="utf-8") as docs, \
         open(os.path.join(out_dir, "duplicates.txt"), "w", encoding="utf-8") as dup_log:
        for url, html in iter_corpus(corpus_dir):
            #Same URL as a page we already have
            url_key = hash64(url)
            if url_key in seen_urls:
                dups["url"] += 1
                continue
            seen_urls.add(url_key)

            #pulling out all the words
            if len(html) >= MAX_PAGE_CHARS:
                truncated += 1
            all_tokens, important_tokens, title_tokens = parse_page(html)
            tf = Counter(all_tokens)

            #exact duplicate case
            checksum = page_checksum(all_tokens)
            if checksum in checksums:
                original = checksums[checksum]
                dups["exact"] += 1
                dup_log.write(f"exact\t{original}\t{url}\n")
                continue

            #near duplicate case
            fp = None
            if len(all_tokens) >= SIMHASH_MIN_TOKENS:
                fp = simhash(tf)
                original = find_near_duplicate(fp, fingerprints, fingerprint_doc_ids)
                if original is not None:
                    dups["near"] += 1
                    dup_log.write(f"near\t{original}\t{url}\n")
                    continue

            #new page-remember it for future duplicate checks.
            checksums[checksum] = doc_id
            if fp is not None:
                fingerprints.append(fp)
                fingerprint_doc_ids.append(doc_id)

            #Add a posting for each word: doc id, count, important count, title count
            imp = Counter(important_tokens)
            title = Counter(title_tokens)
            for term, count in tf.items():
                index[term].extend((doc_id, count, imp.get(term, 0), title.get(term, 0)))
            postings_in_memory += len(tf)

            #record the page's URL and length 
            docs.write(f"{doc_id}\t{url}\t{len(all_tokens)}\n")
            doc_id += 1
            docs_in_batch += 1
            if docs_in_batch >= batch_size or postings_in_memory >= max_postings:
                offload()

    #Space left in memory at the end becomes the last partial
    if index:
        offload()

    # Combine all the partials into the final index.
    print(f"Merging {len(partial_paths)} partial indexes ...")
    index_path = os.path.join(out_dir, "index.txt")
    offsets_path = os.path.join(out_dir, "term_offsets.txt")
    unique_terms = merge_partials(partial_paths, index_path, offsets_path)

    #Collect the numbers for the report: doc count, unique terms, size on disk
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

# Read the command-line options and run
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