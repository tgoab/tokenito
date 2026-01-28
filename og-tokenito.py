# this was done following andrej karpathy tokenizer tutorial on youtube
from collections import Counter
from tqdm import tqdm
import regex as re

class Tokenito():
    
    def _to_utf(self, text):
        tokens = text.encode("utf-8")
        tokens = list(map(int, tokens))
        return tokens

    def _get_stats(self, tokens):
        return Counter(zip(tokens, tokens[1:]))

    def _merge(self, tokens, pair, newtok):
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                new_tokens.append(newtok)
                i += 2  # skip both elements of the pair
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens
    
    @property
    def vocab(self):
        if self.merges:
            _vocab = {idx: bytes([idx]) for idx in range(256)}
            for (p0, p1), idx in self.merges.items():
                _vocab[idx] = _vocab[p0] + _vocab[p1] # this is concatenation
            return _vocab
        else:
            raise Exception("Not available rn, please generate `merges` by training this thing")

    def train(self, text, vocab_size, verbose=False, gpt4=False):
        
        self.merges = dict()

        tokens = self._to_utf(text)
        current_vocab = len(set(tokens))
        if vocab_size < current_vocab:
            raise Exception("vocab_size is expected to be greater than current_vocab size")

        num_merges = vocab_size - current_vocab

        
        for i in tqdm(range(1, num_merges+1)):
            newtok = max(tokens) + i
            stats = self._get_stats(tokens)
            top_pair = max(stats, key=stats.get)
            
            self.merges[top_pair] = newtok
            tokens = self._merge(tokens, top_pair, newtok) #at the end , text is getting encoded

        self.alpha = current_vocab + len(self.merges)
        if verbose:
            print(f"alpha: {self.alpha}")
            print(f"compression ratio: {len(text)/len(tokens):.2f}")

        

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = self._get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf"))) # start with early merges
            if pair not in self.merges:
                break # nothing else can be merged
            idx = self.merges[pair]
            tokens = self._merge(tokens, pair, idx)
        return tokens

    def decode(self, tokens):
        tokens = b"".join(self.vocab[idx] for idx in tokens)
        text = tokens.decode("utf-8", errors="replace")
        return text

from collections import Counter
from tqdm import tqdm
import regex as re
from pprint import pprint

class TokenitoRegex():
    def __init__(self):
        self.GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
        pass
    def _to_utf(self, text):
        tokens = text.encode("utf-8")
        tokens = list(map(int, tokens))
        return tokens

    def _get_stats(self, tokens):
        return Counter(zip(tokens, tokens[1:]))

    def _merge(self, tokens, pair, newtok):
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                new_tokens.append(newtok)
                i += 2  # skip both elements of the pair
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens
    
    @property
    def vocab(self):
        if self.merges:
            _vocab = {idx: bytes([idx]) for idx in range(256)}
            for (p0, p1), idx in self.merges.items():
                _vocab[idx] = _vocab[p0] + _vocab[p1] # this is concatenation
            return _vocab
        else:
            raise Exception("Not available rn, please generate `merges` by training this thing")

    def _top_pair_chunks(self, chunks):
        all_pairs = list()
        for chunk in chunks:
            if len(chunk) < 2: continue
            for pair in zip(chunk, chunk[1:]):
                all_pairs.append(pair)
        
        stats = Counter(all_pairs)
        return max(stats, key=stats.get)

    def get_chunks(self, text):
        chunks = re.findall(self.GPT4_SPLIT_PATTERN, text)
        return chunks

    def get_utf_chunks(self, text):
        chunks = [self._to_utf(chunk) for chunk in self.get_chunks(text)]
        return chunks
    def train(self, text, vocab_size, verbose=False):
        
        self.merges = dict()

        alltokens = self._to_utf(text)
        current_vocab = len(set(alltokens))
        if vocab_size < current_vocab:
            raise Exception("vocab_size is expected to be greater than current_vocab size")


        num_merges = vocab_size - 256
        print(f"{num_merges=}")
        print(vocab_size, current_vocab)


        chunks = re.findall(self.GPT4_SPLIT_PATTERN, text)
        utf_chunks = [self._to_utf(chunk) for chunk in chunks]


        newtok = 256 +1 # after all valid first 255 byte ids, in utf


        for _ in tqdm(range(num_merges)):
            top_pair = self._top_pair_chunks(utf_chunks)

            self.merges[top_pair] = newtok
            for i, chunk in enumerate(utf_chunks):
                utf_chunks[i] = self._merge(chunk, top_pair, newtok)

            
            newtok += 1
            


        

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = self._get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf"))) # start with early merges
            if pair not in self.merges:
                break # nothing else can be merged
            idx = self.merges[pair]
            tokens = self._merge(tokens, pair, idx)
        return tokens

    def decode(self, tokens):
        tokens = b"".join(self.vocab[idx] for idx in tokens)
        text = tokens.decode("utf-8", errors="replace")
        return text


