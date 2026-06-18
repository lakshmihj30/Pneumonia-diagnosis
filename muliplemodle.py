import matplotlib.pyplot as plt
from tensorflow.keras.layers import Input, Flatten, Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications import VGG16, ResNet50, InceptionV3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint
from glob import glob
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
import numpy as np
# Paths
IMAGE_SIZE = [224, 224]
targetsize = (224, 224)
train_path = 'dataset/train'
valid_path = 'dataset/test'

# Data generators
train_datagen = ImageDataGenerator(rescale=1./255,
                                   shear_range=0.2,
                                   zoom_range=0.2,
                                   horizontal_flip=True)

test_datagen = ImageDataGenerator(rescale=1./255)

training_set = train_datagen.flow_from_directory(train_path,
                                                 target_size=targetsize,
                                                 batch_size=64,
                                                 class_mode='categorical')

test_set = test_datagen.flow_from_directory(valid_path,
                                            target_size=targetsize,
                                            batch_size=64,
                                            class_mode='categorical')

# Get number of classes
folders = glob('dataset/train/*')
num_classes = len(folders)

# Function to build models
def build_model(base_model):
    for layer in base_model.layers:
        layer.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    prediction = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=prediction)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Define models
models = {
    "VGG16": build_model(VGG16(input_shape=IMAGE_SIZE + [3], weights='imagenet', include_top=False)),
    "ResNet50": build_model(ResNet50(input_shape=IMAGE_SIZE + [3], weights='imagenet', include_top=False)),
    "InceptionV3": build_model(InceptionV3(input_shape=IMAGE_SIZE + [3], weights='imagenet', include_top=False))
}

# Train and evaluate models
histories = {}
best_accuracy = 0
best_model_name = ""
best_model = None

for name, model in models.items():
    print(f"\nTraining {name} model...")
    checkpoint = ModelCheckpoint(f"{name}_bestT1.h5", monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    
    history = model.fit(
        training_set,
        validation_data=test_set,
        epochs=100,
        steps_per_epoch=len(training_set),
        validation_steps=len(test_set),
        callbacks=[checkpoint]
    )
    
    histories[name] = history
    val_acc = max(history.history['val_accuracy'])
    
    if val_acc > best_accuracy:
        best_accuracy = val_acc
        best_model_name = name
        best_model = model

# Save the best model
best_model.save("best_overall_model.h5")
print(f"\n✅ Best model is {best_model_name} with validation accuracy = {best_accuracy:.4f}")

# ----------- Calculate Testing Accuracy for All Models -----------

testing_accuracies = {}

print("\n Calculating testing accuracy for all models...")

for name, model in models.items():
    print(f"\nTesting accuracy for {name}...")

    # Evaluate model on the test set
    loss, test_acc = model.evaluate(test_set, steps=len(test_set), verbose=1)

    testing_accuracies[name] = test_acc
    print(f"{name} Testing Accuracy = {test_acc:.4f}")

# ----------- Display Best Model's Testing Accuracy -----------

best_model_test_acc = testing_accuracies[best_model_name]

print("\n================ Final Result ================")
print(f" Best Model       : {best_model_name}")
print(f"✔ Validation Acc    : {best_accuracy:.4f}")
print(f"✔ Testing Accuracy  : {best_model_test_acc:.4f}")
print("=============================================\n")

# ----------- Plot Testing Accuracy Comparison Graph -----------

plt.figure(figsize=(10,6))
model_names = list(testing_accuracies.keys())
test_acc_values = list(testing_accuracies.values())

plt.bar(model_names, test_acc_values)
plt.title("Testing Accuracy Comparison Across Models")
plt.xlabel("Models")
plt.ylabel("Testing Accuracy")
plt.ylim(0, 1)
plt.grid(axis='y')
plt.savefig("Model_Testing_Accuracy_Comparison.png")
plt.show()


# Plot comparison graph
plt.figure(figsize=(10,6))
for name, history in histories.items():
    plt.plot(history.history['val_accuracy'], label=f"{name} Val Acc")
plt.title("Model Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.savefig("Model_Comparison_Accuracy.png")
plt.show()


# Dictionary to store metrics for each model
metrics_results = {}

for name, model in models.items():
    print(f"\nEvaluating {name} model on test set...")

    # Get true labels and predictions
    y_true = test_set.classes
    y_pred = model.predict(test_set, steps=len(test_set), verbose=1)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Compute metrics
    precision = precision_score(y_true, y_pred_classes, average='macro')
    recall = recall_score(y_true, y_pred_classes, average='macro')
    f1 = f1_score(y_true, y_pred_classes, average='macro')

    metrics_results[name] = {
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }

    # Print detailed classification report
    print(classification_report(y_true, y_pred_classes, target_names=list(test_set.class_indices.keys())))

# ---- Plot comparison graphs ----
metrics_names = ['Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics_names))
width = 0.25

plt.figure(figsize=(10,6))

for i, (name, results) in enumerate(metrics_results.items()):
    values = [results[m] for m in metrics_names]
    plt.bar(x + i*width, values, width, label=name)

plt.xticks(x + width, metrics_names)
plt.ylabel("Score")
plt.title("Precision, Recall, and F1-Score Comparison")
plt.legend()
plt.savefig("Model_Comparison_Metrics.png")
plt.show()

# Plot comparison graph
plt.figure(figsize=(10,6))
for name, history in histories.items():
    plt.plot(history.history['accuracy'], label=f"{name} Acc")
plt.title("Model Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("Model_accuracy_comparision.png")
plt.show()

# Plot comparison graph
plt.figure(figsize=(10,6))
for name, history in histories.items():
    plt.plot(history.history['loss'], label=f"{name} loss")
plt.title("Model loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.legend()
plt.savefig("Model_loss_comparision.png")
plt.show()