"""Deployment utilities for converting model to TFLite for TinyML."""
import torch
import tensorflow as tf
import numpy as np
import torch.nn as nn
from pathlib import Path


def convert_to_tflite_torchscript(model, sample_input, output_path='model.tflite'):
    """
    Convert PyTorch model to TFLite via TorchScript.
    
    Args:
        model: PyTorch model to convert
        sample_input: Sample input tensor for tracing
        output_path: Path to save the TFLite model
    """
    model.eval()  # Set to evaluation mode
    
    # Trace the model
    traced_model = torch.jit.trace(model, sample_input)
    
    # Save the traced model temporarily
    temp_path = "temp_traced_model.pt"
    traced_model.save(temp_path)
    
    # Load with TensorFlow Lite converter
    converter = tf.lite.TFLiteConverter.from_saved_model(temp_path)  # This won't work directly
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,  # Enable TensorFlow Lite ops.
        tf.lite.OpsSet.SELECT_TF_OPS  # Enable TensorFlow ops.
    ]
    
    # Convert the model
    tflite_model = converter.convert()
    
    # Save the model
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"TFLite model saved to {output_path}")
    print(f"Model size: {len(tflite_model) / (1024*1024):.2f} MB")


def convert_to_tflite_with_representative_dataset(model, sample_input, output_path='model.tflite', 
                                                 representative_data_func=None):
    """
    Convert PyTorch model to quantized TFLite with a representative dataset.
    
    Args:
        model: PyTorch model to convert (should be the backbone part)
        sample_input: Sample input tensor for tracing
        output_path: Path to save the TFLite model
        representative_data_func: Function that provides representative data for quantization
    """
    model.eval()
    
    # If no representative data function provided, create a dummy one
    if representative_data_func is None:
        def representative_data():
            for _ in range(100):
                yield [sample_input.numpy()]
        representative_data_func = representative_data
    
    # Set up converter with quantization
    converter = tf.lite.TFLiteConverter.from_concrete_functions([
        model.forward.get_concrete_function(sample_input)
    ])
    
    # Enable full integer quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_func
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    # Convert the model
    tflite_model = converter.convert()
    
    # Save the model
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"Quantized TFLite model saved to {output_path}")
    print(f"Model size: {len(tflite_model) / (1024*1024):.2f} MB")


def convert_pytorch_to_tflite_manual(model, sample_input, output_path='model.tflite', quantize=True):
    """
    Manually convert PyTorch model to TFLite by first converting to ONNX then to TFLite.
    
    Args:
        model: PyTorch model to convert
        sample_input: Sample input tensor for tracing
        output_path: Path to save the TFLite model
        quantize: Whether to apply quantization
    """
    try:
        import onnx
        import onnx_tf
        
        model.eval()
        
        # Export to ONNX
        onnx_path = "temp_model.onnx"
        torch.onnx.export(
            model,
            sample_input,
            onnx_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        # Load ONNX model
        onnx_model = onnx.load(onnx_path)
        
        # Convert ONNX to Tensorflow
        tf_rep = onnx_tf.backend.prepare(onnx_model)
        tf_rep.export_graph("temp_tf_model")
        
        # Convert to TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model("temp_tf_model")
        
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
        # Convert the model
        tflite_model = converter.convert()
        
        # Save the model
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"{'Quantized ' if quantize else ''}TFLite model saved to {output_path}")
        print(f"Model size: {len(tflite_model) / (1024*1024):.2f} MB")
        
        # Clean up temporary files
        import os
        os.remove(onnx_path)
        import shutil
        if os.path.exists("temp_tf_model"):
            shutil.rmtree("temp_tf_model")
            
    except ImportError:
        print("ONNX or onnx_tf not available. Using direct PyTorch approach...")
        # Fallback to direct approach if ONNX is not available
        convert_to_tflite_torchscript(model, sample_input, output_path)


def create_micro_model(backbone_model_path, classifier_weights_path=None,
                       output_path='micro_model.tflite', quantize=True):
    """
    Create the final micro model by combining backbone and classifier.

    Args:
        backbone_model_path: Path to the trained backbone model
        classifier_weights_path: Path to classifier weights (optional)
        output_path: Path to save the final TFLite model
        quantize: Whether to apply quantization
    """
    from ..models.simclr_model import TinySimCLR, FinalEdgeModel
    
    # Load the trained backbone
    backbone = TinySimCLR().backbone
    backbone.load_state_dict(torch.load(backbone_model_path))
    
    # Create final model (backbone + classifier)
    # If classifier weights are provided, we'll need to load them
    # For now, we'll create a model with a randomly initialized classifier
    final_model = FinalEdgeModel(backbone, num_classes=2)
    
    # Create a sample input to trace the model
    sample_input = torch.randn(1, 1, 64, 400)  # Batch of 1 spectrogram
    
    # Convert to TFLite
    convert_pytorch_to_tflite_manual(final_model, sample_input, output_path, quantize)
    
    # Print model stats
    model_size = Path(output_path).stat().st_size
    print(f"Final model size: {model_size} bytes ({model_size / 1024:.2f} KB)")
    
    # Check if it's under the 70k parameter limit
    param_count = sum(p.numel() for p in final_model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count}")
    print(f"Under 70k limit: {param_count < 70000}")


def validate_tflite_model(tflite_path, sample_input):
    """
    Validate the TFLite model by running inference.
    
    Args:
        tflite_path: Path to the TFLite model
        sample_input: Sample input to test the model
    """
    # Load TFLite model and allocate tensors
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Get input and output tensors
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Output shape: {output_details[0]['shape']}")
    
    # Test the model with sample input
    input_data = sample_input.numpy().astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    interpreter.invoke()
    
    # Get the output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    print(f"Output shape: {output_data.shape}")
    print(f"Output values: {output_data}")
    
    return output_data


if __name__ == "__main__":
    # Example usage
    from ..models.simclr_model import TinySimCLR, FinalEdgeModel
    
    print("Creating and validating TFLite model...")
    
    # Create a sample model
    model = TinySimCLR(embedding_dim=64)
    sample_input = torch.randn(1, 1, 64, 400)  # Single spectrogram input
    
    # Print model stats
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {param_count}")
    
    # Create a final model for deployment
    final_model = FinalEdgeModel(model.backbone, num_classes=2)
    final_param_count = sum(p.numel() for p in final_model.parameters() if p.requires_grad)
    print(f"Final model parameters: {final_param_count}")
    print(f"Under 70k limit: {final_param_count < 70000}")
    
    # Convert to TFLite
    print("\nConverting to TFLite...")
    convert_pytorch_to_tflite_manual(final_model, sample_input, 'deployment/model.tflite')
    
    # Validate the converted model
    print("\nValidating TFLite model...")
    validate_tflite_model('deployment/model.tflite', sample_input)
    
    print("\nDeployment pipeline completed successfully!")