"""
Tokenization and stemming shared by the indexer and the search component.

Tokens are all alphanumeric sequences after lowercasing, in any language
("café", "naïve" and "résumé" stay whole words). Two additions keep common
technical terms searchable:
  - Language-style names of 1-2 characters followed by "++" or "#" are also
    indexed whole: "C++" -> "c" AND "c++", "C#" -> "c" AND "c#". The plain
    alphanumeric token is kept too, so every alphanumeric sequence is indexed.
    In a query, "c++" becomes only "c++", so it finds pages about C++.
  - Hyphenated words of 2-3 alphabetic parts are also indexed joined together:
    "Wi-Fi" -> "wi", "fi" AND "wifi", so a query for "wifi" finds pages that
    wrote "Wi-Fi". In a query, a hyphenated word becomes only its joined form
    ("wi-fi" -> "wifi"), which matches pages that wrote either spelling.
No stop-word removal (per the assignment spec). Every token is Porter-stemmed.
The same functions MUST be used on queries so query terms match index terms.
"""

import re
from functools import lru_cache

from nltk.stem import PorterStemmer

# [^\W_] = any Unicode letter or digit (\w without the underscore)
_ALNUM = r"[^\W_]+"
# "c++", "c#", "g++", "f#": 1-2 characters (starting with a letter) right before "++"/"#",
# not preceded by another letter/digit (so "mac#" is not "c#")
_TECH = r"(?<![^\W_])[^\W\d_][^\W_]?(?:\+\+|#)(?![^\W_]|[+#])"
_ALNUM_RE = re.compile(_ALNUM)
_TECH_RE = re.compile(_TECH)
_QUERY_RE = re.compile(_TECH + "|" + _ALNUM)   # technical name first, else plain token
# 2-3 alphabetic parts joined by single hyphens, not part of a longer chain
_HYPHEN_RE = re.compile(r"(?<![\w-])[^\W\d_]+(?:-[^\W\d_]+){1,2}(?![\w-])")
_stemmer = PorterStemmer()


# Cache size is a memory/speed trade-off: word frequencies are very skewed, so a
# small cache still catches most lookups. (A 500,000-entry cache used ~120 MB;
# 10,000 entries indexed the corpus just as fast.)
@lru_cache(maxsize=10_000)
def stem(token: str) -> str:
  """Porter-stem a single lowercase token (cached: stemming is the hot path)."""
  return _stemmer.stem(token)


def words(text: str, query: bool = False) -> list[str]:
  """Split text into lowercase (unstemmed) tokens."""
  text = text.lower()
  if query:
    # "wi-fi" -> "wifi" (matches pages that wrote "wifi" or "Wi-Fi"); "c++" stays "c++"
    return _QUERY_RE.findall(_HYPHEN_RE.sub(lambda m: m.group().replace("-", ""), text))
  joined = [m.replace("-", "") for m in _HYPHEN_RE.findall(text)]
  return _ALNUM_RE.findall(text) + _TECH_RE.findall(text) + joined


def tokenize(text: str, query: bool = False) -> list[str]:
  """Split text into tokens and stem each one."""
  return [stem(t) for t in words(text, query)]
