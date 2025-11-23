use crate::model::tensor::{Tensor4D, Tensor2D};
use rand::Rng;

pub trait Layer {
    fn forward(&mut self, input: &Tensor4D) -> Tensor4D;
    fn update_weights(&mut self, learning_rate: f64);
}

pub struct Conv2D {
    pub weights: Tensor4D,
    pub biases: Tensor4D,
    pub stride: usize,
    pub padding: usize,
    pub output_shape: (usize, usize, usize, usize),
}

impl Conv2D {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        input_height: usize,
        input_width: usize,
    ) -> Self {
        let weights = Tensor4D::random((out_channels, in_channels, kernel_size, kernel_size));
        let biases = Tensor4D::random((out_channels, 1, 1, 1));

        let output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
        let output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
        let output_shape = (1, out_channels, output_height, output_width);

        Conv2D {
            weights,
            biases,
            stride,
            padding,
            output_shape,
        }
    }
}

impl Layer for Conv2D {
    fn forward(&mut self, input: &Tensor4D) -> Tensor4D {
        let (_, in_channels, input_height, input_width) = input.shape;
        let (_, out_channels, output_height, output_width) = self.output_shape;
        let (_, _, kernel_height, kernel_width) = self.weights.shape;

        let mut output = Tensor4D::new(self.output_shape);

        for out_c in 0..out_channels {
            for i in 0..output_height {
                for j in 0..output_width {
                    let mut sum = self.biases.get(out_c, 0, 0, 0);

                    for in_c in 0..in_channels {
                        for ki in 0..kernel_height {
                            for kj in 0..kernel_width {
                                let input_i = (i * self.stride + ki).checked_sub(self.padding).unwrap_or(0);
                                let input_j = (j * self.stride + kj).checked_sub(self.padding).unwrap_or(0);

                                if input_i < input_height && input_j < input_width {
                                    sum += input.get(0, in_c, input_i, input_j) *
                                           self.weights.get(out_c, in_c, ki, kj);
                                }
                            }
                        }
                    }

                    output.set(0, out_c, i, j, sum);
                }
            }
        }
        
        output
    }

    fn update_weights(&mut self, _learning_rate: f64) {
        // Mise à jour simplifiée pour l'instant
    }
}

pub struct MaxPool2D {
    pub pool_size: usize,
    pub stride: usize,
    pub output_shape: (usize, usize, usize, usize),
}

impl MaxPool2D {
    pub fn new(pool_size: usize, stride: usize, input_shape: (usize, usize, usize, usize)) -> Self {
        let (batch, channels, height, width) = input_shape;
        let output_height = (height - pool_size) / stride + 1;
        let output_width = (width - pool_size) / stride + 1;
        let output_shape = (batch, channels, output_height, output_width);

        MaxPool2D {
            pool_size,
            stride,
            output_shape,
        }
    }
}

impl Layer for MaxPool2D {
    fn forward(&mut self, input: &Tensor4D) -> Tensor4D {
        let (batch, channels, input_height, input_width) = input.shape;
        let (_, _, output_height, output_width) = self.output_shape;

        let mut output = Tensor4D::new(self.output_shape);

        for b in 0..batch {
            for c in 0..channels {
                for i in 0..output_height {
                    for j in 0..output_width {
                        let mut max_val = f64::MIN;

                        for pi in 0..self.pool_size {
                            for pj in 0..self.pool_size {
                                let input_i = i * self.stride + pi;
                                let input_j = j * self.stride + pj;

                                if input_i < input_height && input_j < input_width {
                                    let val = input.get(b, c, input_i, input_j);
                                    if val > max_val {
                                        max_val = val;
                                    }
                                }
                            }
                        }

                        output.set(b, c, i, j, max_val);
                    }
                }
            }
        }

        output
    }

    fn update_weights(&mut self, _learning_rate: f64) {
        // Pas de poids dans le pooling
    }
}

pub struct Flatten;

impl Flatten {
    pub fn new() -> Self {
        Flatten
    }
}

impl Layer for Flatten {
    fn forward(&mut self, input: &Tensor4D) -> Tensor4D {
        let flat_size = input.shape.0 * input.shape.1 * input.shape.2 * input.shape.3;
        Tensor4D::from_vec(input.flatten(), (input.shape.0, flat_size, 1, 1))
    }

    fn update_weights(&mut self, _learning_rate: f64) {
        // Pas de poids dans flatten
    }
}

pub struct Dense {
    pub weights: Tensor2D,
    pub biases: Tensor2D,
    pub output_size: usize,
}

impl Dense {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        let weights = Tensor2D::random((input_size, output_size));
        let biases = Tensor2D::random((1, output_size));

        Dense {
            weights,
            biases,
            output_size,
        }
    }

    pub fn forward_2d(&mut self, input: &Tensor2D) -> Tensor2D {
        let dot_result = input.dot(&self.weights).unwrap();
        
        let mut output = dot_result;
        for i in 0..output.shape.0 {
            for j in 0..output.shape.1 {
                output.data[i][j] += self.biases.data[0][j];
            }
        }
        
        output
    }
}

impl Layer for Dense {
    // Dans layers.rs - Dense layer améliorée

    fn forward(&mut self, input: &Tensor4D) -> Tensor4D {
        let input_2d = Tensor2D::from_vec(input.flatten(), (input.shape.0, input.shape.1 * input.shape.2 * input.shape.3));
        let output_2d = self.forward_2d(&input_2d);
        Tensor4D::from_vec(output_2d.flatten_to_vec(), (output_2d.shape.0, output_2d.shape.1, 1, 1))
    }

    fn update_weights(&mut self, learning_rate: f64) {
        // Mise à jour plus intelligente des poids
        let mut rng = rand::rng();
        for i in 0..self.weights.shape.0 {
            for j in 0..self.weights.shape.1 {
                // Ajouter un peu de bruit pour éviter les minima locaux
                let noise = (rng.random::<f64>() - 0.5) * 0.01;
                self.weights.data[i][j] -= learning_rate * (self.weights.data[i][j] * 0.01 + noise);
            }
        }
        for j in 0..self.biases.shape.1 {
            let noise = (rng.random::<f64>() - 0.5) * 0.005;
            self.biases.data[0][j] -= learning_rate * (self.biases.data[0][j] * 0.01 + noise);
        }
    }

}