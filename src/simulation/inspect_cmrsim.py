
import inspect
import cmrsim
import tensorflow as tf

from cmrsim.bloch import GeneralBlochOperator

print("=" * 50)
print("ENVIRONMENT")
print("=" * 50)

print("CMRsim:", cmrsim.__file__)
print("TensorFlow:", tf.__version__)
print("Devices:", tf.config.list_physical_devices())

print("\n" + "=" * 50)
print("GENERAL BLOCH OPERATOR")
print("=" * 50)

print("\nConstructor:")
print(inspect.signature(GeneralBlochOperator))

print("\nSimulation call:")
print(inspect.signature(GeneralBlochOperator.__call__))

print("\nSimulation documentation:")
print(inspect.getdoc(GeneralBlochOperator.__call__))
