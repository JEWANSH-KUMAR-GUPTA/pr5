max_vocab = 10000
sequence_len = 250

vectorize_layer = tf.keras.layers.TextVectorization(
    max_tokens=max_vocab,
    output_mode='int',
    output_sequence_length=sequence_len
)

vectorize_layer.adapt(train_data.map(lambda x, y: x))
