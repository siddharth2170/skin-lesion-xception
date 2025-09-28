import tensorflow as tf
from tensorflow.keras import layers, models
from .config import IMG_SIZE, LEARNING_RATE, CLASSES
from .utils import MacroF1

def build_model():
    base = tf.keras.applications.Xception(
        include_top=False,
        weights='imagenet',
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'
    )

    # Freeze first 21 layers, fine-tune the rest
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= 21)

    x = base.output
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.BatchNormalization()(x)
    out = layers.Dense(len(CLASSES), activation='softmax')(x)

    model = models.Model(inputs=base.input, outputs=out)

    opt = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=opt,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            MacroF1(num_classes=len(CLASSES))
        ]
    )
    return model
