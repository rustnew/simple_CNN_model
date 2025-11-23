use rand::rngs::ThreadRng;
use rand::Rng;

#[derive(Clone, Debug)]
pub struct Tensor4D {
    pub data: Vec<Vec<Vec<Vec<f64>>>>,
    pub shape: (usize, usize, usize, usize),
}

impl Tensor4D {
    pub fn new(shape: (usize, usize, usize, usize)) -> Self {
        let (b, c, h, w) = shape;
        let data = vec![vec![vec![vec![0.0; w]; h]; c]; b];
        Tensor4D { data, shape }
    }

    pub fn random(shape: (usize, usize, usize, usize)) -> Self {
        let mut rng: ThreadRng = rand::rng();
        let (b, c, h, w) = shape;
        let mut data = vec![vec![vec![vec![0.0; w]; h]; c]; b];
        
        for i in 0..b {
            for j in 0..c {
                for k in 0..h {
                    for l in 0..w {
                        data[i][j][k][l] = rng.random::<f64>() * 2.0 - 1.0;
                    }
                }
            }
        }
        
        Tensor4D { data, shape }
    }

    pub fn from_vec(data: Vec<f64>, shape: (usize, usize, usize, usize)) -> Self {
        let (b, c, h, w) = shape;
        let mut tensor = Self::new(shape);
        let mut idx = 0;
        
        for i in 0..b {
            for j in 0..c {
                for k in 0..h {
                    for l in 0..w {
                        if idx < data.len() {
                            tensor.data[i][j][k][l] = data[idx];
                            idx += 1;
                        }
                    }
                }
            }
        }
        tensor
    }

    pub fn get(&self, b: usize, c: usize, h: usize, w: usize) -> f64 {
        self.data[b][c][h][w]
    }

    pub fn set(&mut self, b: usize, c: usize, h: usize, w: usize, value: f64) {
        self.data[b][c][h][w] = value;
    }

    pub fn flatten(&self) -> Vec<f64> {
        let mut result = Vec::new();
        for i in 0..self.shape.0 {
            for j in 0..self.shape.1 {
                for k in 0..self.shape.2 {
                    for l in 0..self.shape.3 {
                        result.push(self.data[i][j][k][l]);
                    }
                }
            }
        }
        result
    }

    pub fn map(&mut self, f: impl Fn(f64) -> f64) {
        for i in 0..self.shape.0 {
            for j in 0..self.shape.1 {
                for k in 0..self.shape.2 {
                    for l in 0..self.shape.3 {
                        self.data[i][j][k][l] = f(self.data[i][j][k][l]);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor2D {
    pub data: Vec<Vec<f64>>,
    pub shape: (usize, usize),
}

impl Tensor2D {
    pub fn new(shape: (usize, usize)) -> Self {
        let (rows, cols) = shape;
        let data = vec![vec![0.0; cols]; rows];
        Tensor2D { data, shape }
    }

    pub fn random(shape: (usize, usize)) -> Self {
        let mut rng: ThreadRng = rand::rng();
        let (rows, cols) = shape;
        let mut data = vec![vec![0.0; cols]; rows];
        
        for i in 0..rows {
            for j in 0..cols {
                data[i][j] = rng.random::<f64>() * 2.0 - 1.0;
            }
        }
        
        Tensor2D { data, shape }
    }

    pub fn from_vec(data: Vec<f64>, shape: (usize, usize)) -> Self {
        let (rows, cols) = shape;
        let mut tensor = Self::new(shape);
        let mut idx = 0;
        
        for i in 0..rows {
            for j in 0..cols {
                if idx < data.len() {
                    tensor.data[i][j] = data[idx];
                    idx += 1;
                }
            }
        }
        tensor
    }

    pub fn dot(&self, other: &Tensor2D) -> Result<Tensor2D, String> {
        if self.shape.1 != other.shape.0 {
            return Err("Shape mismatch for dot product".to_string());
        }

        let (rows1, cols1) = self.shape;
        let (_, cols2) = other.shape;
        let mut result = Tensor2D::new((rows1, cols2));

        for i in 0..rows1 {
            for j in 0..cols2 {
                let mut sum = 0.0;
                for k in 0..cols1 {
                    sum += self.data[i][k] * other.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }

        Ok(result)
    }

    pub fn transpose(&self) -> Tensor2D {
        let (rows, cols) = self.shape;
        let mut result = Tensor2D::new((cols, rows));
        
        for i in 0..rows {
            for j in 0..cols {
                result.data[j][i] = self.data[i][j];
            }
        }
        
        result
    }

    pub fn flatten_to_vec(&self) -> Vec<f64> {
        let mut result = Vec::new();
        for i in 0..self.shape.0 {
            for j in 0..self.shape.1 {
                result.push(self.data[i][j]);
            }
        }
        result
    }
}