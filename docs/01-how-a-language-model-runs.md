# 1. How a language model runs

A language model does one thing: it reads some text and gives a score to every possible next piece of text. We pick the best one, add it to the text, and ask again. An inference engine is the program that does this quickly.

```
text -> tokens -> vectors -> 30 layers -> scores -> next token -> repeat
```

- **Token:** a piece of text with a number. SmolLM2 knows 49,152 of them.
- **Vector:** each token becomes 576 numbers. The layers adjust these numbers until they describe what should come next.
- **Layer:** two steps. *Attention* lets a token collect information from earlier tokens. The *feed-forward* part then works on each token alone.

The code is in [engine/model.py](../engine/model.py). It depends on three functions in [engine/ops.py](../engine/ops.py), explained here.

## Part 1: softmax

Attention gives each earlier token a score. Softmax turns the scores into shares that add up to 1.

Example with the scores 0 and 1.0986:

1. Take `exp` of each: 1 and 3.
2. Add them: 4.
3. Divide: 0.25 and 0.75.

**The trap:** `exp(1000)` does not fit in a float and becomes infinity. Subtract the largest score from all scores first. The shares stay the same, because `exp(a - m) = exp(a) / exp(m)`, and the `exp(m)` cancels out in the division.

**In NumPy:** the input has several axes and only the last one is summed. `keepdims=True` keeps the shape ready for the division.

## Part 2: RMSNorm

After many layers the numbers could grow or shrink without limit. RMSNorm brings each vector back to a typical size of 1. RMS means *root mean square*, and you compute it from right to left: square, mean, root.

Example with the vector (1, 7):

1. Square: 1 and 49.
2. Mean: 25.
3. Root: 5.
4. Divide the vector by it: 0.2 and 1.4.

Then multiply by `weight`, which the model learned. The small `eps` goes inside the root, so a vector of zeros does not cause a division by zero.

## Part 3: rotary position embedding (RoPE)

Attention alone does not know the order of the words. RoPE adds it by rotating the queries and keys. A token at position 5 is turned five times as far as a token at position 1.

The numbers of a vector are grouped into pairs, and each pair is a point on a flat map that gets rotated:

```
new a = a * cos - b * sin
new b = b * cos + a * sin
```

Example: the point (1, 3) turned by 90 degrees (cos 0, sin 1) becomes (-3, 1).

**Why it works:** attention compares a query and a key with a dot product. If both are rotated, only the *difference* of their angles matters, and that is the distance between the two tokens.

**The trap:** the pairs are not neighbours. The first half of the vector holds every `a` and the second half every `b`. Also, `new b` needs the *old* `a`, so do not overwrite it.

## The KV cache

To write token 100, attention needs the keys and values of tokens 1 to 99. They never change, so the engine stores them and only computes the new one. Without the cache, every new token would mean reading the whole text again.

The price is memory. Per token, SmolLM2-135M stores 30 layers × 2 (key and value) × 3 heads × 64 numbers = 11,520 numbers, or 46 KB in float32.

## Test yourself

1. Why does subtracting the largest score not change the result of softmax?
2. Why does attention set the scores of later tokens to minus infinity and not to 0?
3. What would go wrong without RoPE for "dog bites man" and "man bites dog"?
4. SmolLM2-135M has 9 query heads and only 3 key/value heads. What does this save?
5. Reading a prompt of 100 tokens at once is much faster per token than writing 100 tokens. Why?
