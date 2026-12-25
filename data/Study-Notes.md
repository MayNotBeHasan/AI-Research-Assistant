# Page 1 - Training and validation

Training data is used to update a model's parameters. Validation data is held aside to estimate performance on examples not used for those updates. A separate test set is useful when many choices have been made using validation results.

In the Meridian classroom experiment, the dataset contains 800 examples. The training split has 640 examples and the validation split has 160. The split is made before any model fitting.

Overfitting occurs when a model learns details of the training examples that do not transfer well. Compare training and validation loss over time to look for signs of overfitting.

# Page 2 - Tokens and embeddings

A tokenizer divides text into units called tokens. A token may be a word, a word fragment or punctuation. Token counts depend on the tokenizer.

An embedding represents a text unit as a numeric vector. A sentence embedding combines information from the sentence into a fixed-length vector. Similar meanings can have nearby vectors even when the words differ.

The classroom MiniLM encoder produces vectors with 384 dimensions. Normalize each vector to length one before comparing it with cosine similarity.

# Page 3 - Semantic similarity

Cosine similarity is the dot product of two vectors divided by the product of their lengths. For unit vectors, cosine similarity equals their dot product. Higher values indicate more similar directions.

The Meridian retrieval exercise returns the top four passages for each question. A similarity score alone does not prove that a passage answers the question.

A retrieval threshold can reject weak matches. Select the threshold using examples of answerable and unanswerable questions. A threshold can also reject useful evidence.

# Page 4 - Document chunking

Chunking splits a long document into smaller passages before embedding. Store the page number and document name with every chunk so a reader can locate the source.

The classroom comparison uses chunk sizes of 350 and 800 characters with overlaps of 60 and 120 characters respectively. Chunks are split at word boundaries when possible.

Small chunks can isolate a precise answer. Larger chunks can preserve surrounding context. Overlap helps keep a sentence near a boundary from being separated from its neighbors.

# Page 5 - Retrieval-augmented generation

Retrieval-augmented generation supplies retrieved passages to a generator before it answers. The generator should use the supplied evidence and cite the source pages.

If the document does not contain enough evidence, the study assistant returns the message I could not find this in the document. The assistant should avoid inventing a page reference.

The classroom pipeline first embeds the question, then ranks chunks by similarity, then selects evidence for the answer. The document remains separate from the model's learned parameters.

# Page 6 - Evaluating retrieval

A retrieval evaluation checks whether the returned passages contain the answer. Page recall at k measures whether an expected page appears among the first k results.

The Meridian exercise uses ten questions. Eight are answerable from the notes and two are outside their scope. The evaluation records the retrieved pages for both chunk sizes.

A useful review checks the answer text, the cited page and whether the system declines unsupported questions. A small evaluation set cannot establish performance for every document.