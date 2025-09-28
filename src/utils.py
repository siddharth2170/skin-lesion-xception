import numpy as np
import tensorflow as tf

class MacroF1(tf.keras.metrics.Metric):
    def __init__(self, num_classes, name='macro_f1', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.tp = self.add_weight(shape=(num_classes,), initializer='zeros', name='tp')
        self.fp = self.add_weight(shape=(num_classes,), initializer='zeros', name='fp')
        self.fn = self.add_weight(shape=(num_classes,), initializer='zeros', name='fn')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.argmax(y_true, axis=-1)
        y_pred = tf.argmax(y_pred, axis=-1)

        for c in range(self.num_classes):
            y_true_c = tf.equal(y_true, c)
            y_pred_c = tf.equal(y_pred, c)
            tp = tf.reduce_sum(tf.cast(tf.logical_and(y_true_c, y_pred_c), tf.float32))
            fp = tf.reduce_sum(tf.cast(tf.logical_and(tf.logical_not(y_true_c), y_pred_c), tf.float32))
            fn = tf.reduce_sum(tf.cast(tf.logical_and(y_true_c, tf.logical_not(y_pred_c)), tf.float32))

            self.tp[c].assign_add(tp)
            self.fp[c].assign_add(fp)
            self.fn[c].assign_add(fn)

    def result(self):
        precision = tf.math.divide_no_nan(self.tp, self.tp + self.fp)
        recall = tf.math.divide_no_nan(self.tp, self.tp + self.fn)
        f1 = tf.math.divide_no_nan(2 * precision * recall, precision + recall)
        return tf.reduce_mean(f1)

    def reset_states(self):
        for var in self.variables:
            var.assign(tf.zeros_like(var))
