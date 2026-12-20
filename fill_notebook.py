import json

cells = {
    2: """tf.random.set_seed(42)
np.random.seed(42)

# One-hot encode the categorical columns.
dataset = pd.get_dummies(
    dataset, columns=['sex', 'smoker', 'region'],
    drop_first=True, dtype=float)

train_dataset = dataset.sample(frac=0.8, random_state=42)
test_dataset = dataset.drop(train_dataset.index)

train_labels = train_dataset.pop('expenses')
test_labels = test_dataset.pop('expenses')

normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(train_dataset))

model = keras.Sequential([
    normalizer,
    layers.Dense(64, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae'])

history = model.fit(
    train_dataset, train_labels,
    epochs=200,
    validation_split=0.2,
    verbose=0)

loss, mae = model.evaluate(test_dataset, test_labels, verbose=0)
print('Mean absolute error on test set:', mae)
""",
}

with open('fcc_predict_health_costs_with_regression.ipynb') as f:
    nb = json.load(f)

# tensorflow_docs is only used for an optional plotting helper and
# is not needed to train or evaluate the model.
src0 = ''.join(nb['cells'][0]['source'])
keep = [line for line in src0.splitlines()
        if 'tensorflow_docs' not in line
        and 'pip install' not in line]
nb['cells'][0]['source'] = chr(10).join(keep).splitlines(keepends=True)

for index, source in cells.items():
    nb['cells'][index]['source'] = source.splitlines(keepends=True)
    nb['cells'][index]['outputs'] = []
    nb['cells'][index]['execution_count'] = None

with open('fcc_predict_health_costs_with_regression.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print('notebook updated')
