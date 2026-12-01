import re
from functools import lru_cache

from nltk.stem import PorterStemmer

# Any run of letters or digits, in any language. Underscores split words
_ALNUM = r"[^\W_]+"
_TECH = r"(?<![^\W_])[^\W\d_][^\W_]?(?:\+\+|#)(?![^\W_]|[+#])"
_ALNUM_RE = re.compile(_ALNUM)
_TECH_RE = re.compile(_TECH)
_QUERY_RE = re.compile(_TECH + "|" + _ALNUM)
_HYPHEN_RE = re.compile(r"(?<![\w-])[^\W\d_]+(?:-[^\W\d_]+){1,2}(?![\w-])")
_stemmer = PorterStemmer()

# Porter stemming (running -> run), cached since the same words come up constantly.
@lru_cache(maxsize=10_000)
def stem(token: str) -> str:
  return _stemmer.stem(token)

# Split text into lowercase words. Indexing and queries are handled a little differently.
def words(text: str, query: bool = False) -> list[str]:
  text = text.lower()
  if query:
    return _QUERY_RE.findall(_HYPHEN_RE.sub(lambda m: m.group().replace("-", ""), text))
  joined = [m.replace("-", "") for m in _HYPHEN_RE.findall(text)]
  return _ALNUM_RE.findall(text) + _TECH_RE.findall(text) + joined

# Split into words, then stem each one, whichis what goes into the index and what queries get matched with.
def tokenize(text: str, query: bool = False) -> list[str]:
  return [stem(t) for t in words(text, query)]