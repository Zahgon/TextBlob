"""Various noun phrase extractors."""

import nltk

from textblob.base import BaseNPExtractor
from textblob.decorators import requires_nltk_corpus
from textblob.taggers import PatternTagger
from textblob.utils import filter_insignificant, tree2str


class ChunkParser(nltk.ChunkParserI):
    _trained: bool

    def __init__(self):
        self._trained = False

    @requires_nltk_corpus
    def train(self):
        """Train the Chunker on the ConLL-2000 corpus."""
        train_data = [
            [(t, c) for _, t, c in nltk.chunk.tree2conlltags(sent)]
            for sent in nltk.corpus.conll2000.chunked_sents(
                "train.txt", chunk_types=["NP"]
            )
        ]
        unigram_tagger = nltk.UnigramTagger(train_data)
        self.tagger = nltk.BigramTagger(train_data, backoff=unigram_tagger)
        self._trained = True

    def parse(self, tokens):
        """Return the parse tree for the sentence."""
        if not self._trained:
            self.train()
        pos_tags = [pos for (_, pos) in tokens]
        tagged_pos_tags = self.tagger.tag(pos_tags)
        chunktags = [chunktag for (_, chunktag) in tagged_pos_tags]
        conlltags = [
            (word, pos, chunktag)
            for ((word, pos), chunktag) in zip(tokens, chunktags)
        ]
        return nltk.chunk.conlltags2tree(conlltags)


class ConllExtractor(BaseNPExtractor):
    """A noun phrase extractor that uses chunk parsing trained with the
    ConLL-2000 training corpus.
    """

    POS_TAGGER = PatternTagger()

    # The context-free grammar with which to filter the noun phrases
    CFG = {
        ("NNP", "NNP"): "NNP",
        ("NN", "NN"): "NNI",
        ("NNI", "NN"): "NNI",
        ("JJ", "JJ"): "JJ",
        ("JJ", "NN"): "NNI",
    }

    # POS suffixes that will be ignored
    INSIGNIFICANT_SUFFIXES = ["DT", "CC", "PRP$", "PRP"]

    def __init__(self, parser=None):
        self.parser = ChunkParser() if not parser else parser

    def extract(self, text):
        """Return a list of noun phrases (strings) for body of text."""
        pass

    def _parse_sentence(self, sentence):
        """Tag and parse a sentence (a plain, untagged string)."""
        pass


class FastNPExtractor(BaseNPExtractor):
    """A fast and simple noun phrase extractor.

    Credit to Shlomi Babluk. Link to original blog post:

        http://thetokenizer.com/2013/05/09/efficient-way-to-extract-the-main-topics-of-a-sentence/
    """

    _trained: bool

    CFG = {
        ("NNP", "NNP"): "NNP",
        ("NN", "NN"): "NNI",
        ("NNI", "NN"): "NNI",
        ("JJ", "JJ"): "JJ",
        ("JJ", "NN"): "NNI",
    }

    def __init__(self):
        self._trained = False

    @requires_nltk_corpus
    def train(self):
        train_data = nltk.corpus.brown.tagged_sents(categories="news")
        regexp_tagger = nltk.RegexpTagger(
            [
                (r"^-?[0-9]+(.[0-9]+)?$", "CD"),
                (r"(-|:|;)$", ":"),
                (r"\'*$", "MD"),
                (r"(The|the|A|a|An|an)$", "AT"),
                (r".*able$", "JJ"),
                (r"^[A-Z].*$", "NNP"),
                (r".*ness$", "NN"),
                (r".*ly$", "RB"),
                (r".*s$", "NNS"),
                (r".*ing$", "VBG"),
                (r".*ed$", "VBD"),
                (r".*", "NN"),
            ]
        )
        unigram_tagger = nltk.UnigramTagger(train_data, backoff=regexp_tagger)
        self.tagger = nltk.BigramTagger(train_data, backoff=unigram_tagger)
        self._trained = True
        return None

    def _tokenize_sentence(self, sentence):
        """Split the sentence into single words/tokens"""
        pass

    def extract(self, text):
        """Return a list of noun phrases (strings) for body of text."""
        pass


### Utility methods ###


def _normalize_tags(chunk):
    """Normalize the corpus tags.
    ("NN", "NN-PL", "NNS") -> "NN"
    """
    pass


def _is_match(tagged_phrase, cfg):
    """Return whether or not a tagged phrases matches a context-free grammar."""
    pass
