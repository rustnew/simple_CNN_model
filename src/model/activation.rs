use crate::model::tensor::{Tensor4D, Tensor2D};

pub trait Activation {
    fn forward(&self, input: &Tensor4D) -> Tensor4D;
}

pub struct ReLU;

impl Activation for ReLU {
    fn forward(&self, input: &Tensor4D) -> Tensor4D {
        let mut output = input.clone();
        output.map(|x| if x > 0.0 { x } else { 0.0 });
        output
    }
}

pub struct Softmax;

impl Softmax {
    pub fn forward_2d(input: &Tensor2D) -> Tensor2D {
        let (rows, cols) = input.shape;
        let mut output = Tensor2D::new((rows, cols));
        
        for i in 0..rows {
            let mut max_val = f64::MIN;
            for j in 0..cols {
                if input.data[i][j] > max_val {
                    max_val = input.data[i][j];
                }
            }
            
            let mut exp_sum = 0.0;
            for j in 0..cols {
                let exp_val = (input.data[i][j] - max_val).exp();
                output.data[i][j] = exp_val;
                exp_sum += exp_val;
            }
            
            for j in 0..cols {
                output.data[i][j] /= exp_sum;
            }
        }
        
        output
    }

    pub fn backward_2d(output: &Tensor2D, targets: &[usize]) -> Tensor2D {
        let (batch_size, num_classes) = output.shape;
        let mut grad = Tensor2D::new((batch_size, num_classes));
        
        for i in 0..batch_size {
            for j in 0..num_classes {
                let target = if j == targets[i] { 1.0 } else { 0.0 };
                grad.data[i][j] = output.data[i][j] - target;
            }
        }
        
        grad
    }
}