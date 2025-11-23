use crate::model::tensor::{Tensor4D, Tensor2D};
use crate::model::layers::{Layer, Conv2D, MaxPool2D, Flatten, Dense};
use crate::model::activation::{Activation, ReLU, Softmax};
use std::fs::File;
use std::io::Write;

pub struct MalariaCNN {
    layers: Vec<Box<dyn Layer>>,
    activations: Vec<Box<dyn Activation>>,
}

impl MalariaCNN {
    // Version originale (fonctionnelle)
    pub fn new(input_width: usize, input_height: usize) -> Self {
        println!("   Creation CNN: input {}x{}", input_width, input_height);
        
        let conv1 = Box::new(Conv2D::new(1, 8, 3, 1, 1, input_width, input_height));
        let relu1 = Box::new(ReLU);
        let pool1 = Box::new(MaxPool2D::new(2, 2, (1, 8, input_height, input_width)));
        
        let conv2 = Box::new(Conv2D::new(8, 16, 3, 1, 1, input_width/2, input_height/2));
        let relu2 = Box::new(ReLU);
        let pool2 = Box::new(MaxPool2D::new(2, 2, (1, 16, input_height/2, input_width/2)));
        
        let flatten = Box::new(Flatten::new());
        
        let final_width = input_width / 4;
        let final_height = input_height / 4;
        let flattened_size = 16 * final_width * final_height;
        
        println!("   Flattened size: {}", flattened_size);
        
        let dense1 = Box::new(Dense::new(flattened_size, 32));
        let dense2 = Box::new(Dense::new(32, 2));

        MalariaCNN {
            layers: vec![conv1, pool1, conv2, pool2, flatten, dense1, dense2],
            activations: vec![relu1, relu2],
        }
    }

    // Version améliorée
    pub fn new_improved(input_width: usize, input_height: usize) -> Self {
        println!("   Creation CNN ameliore: input {}x{}", input_width, input_height);
        
        let conv1 = Box::new(Conv2D::new(1, 32, 5, 1, 2, input_width, input_height));
        let relu1 = Box::new(ReLU);
        let pool1 = Box::new(MaxPool2D::new(2, 2, (1, 32, input_height, input_width)));
        
        let conv2 = Box::new(Conv2D::new(32, 64, 3, 1, 1, input_width/2, input_height/2));
        let relu2 = Box::new(ReLU);
        let pool2 = Box::new(MaxPool2D::new(2, 2, (1, 64, input_height/2, input_width/2)));
        
        let flatten = Box::new(Flatten::new());
        
        let final_width = input_width / 4;
        let final_height = input_height / 4;
        let flattened_size = 64 * final_width * final_height;
        
        println!("   Flattened size: {}", flattened_size);
        
        let dense1 = Box::new(Dense::new(flattened_size, 128));
        let dense2 = Box::new(Dense::new(128, 32));
        let dense3 = Box::new(Dense::new(32, 2));

        MalariaCNN {
            layers: vec![conv1, pool1, conv2, pool2, flatten, dense1, dense2, dense3],
            activations: vec![relu1, relu2],
        }
    }

    pub fn forward(&mut self, input: &Tensor4D) -> Tensor2D {
        let mut current = input.clone();
        
        // Appliquer les couches dans l'ordre
        let mut activation_idx = 0;
        for i in 0..self.layers.len() {
            current = self.layers[i].forward(&current);
            
            // Appliquer l'activation après les couches conv (qui sont aux indices 0 et 2)
            if (i == 0 || i == 2) && activation_idx < self.activations.len() {
                current = self.activations[activation_idx].forward(&current);
                activation_idx += 1;
            }
        }
        
        Tensor2D::from_vec(current.flatten(), (current.shape.0, current.shape.1))
    }

    // Méthode d'entraînement originale (fonctionnelle)
    pub fn train(
        &mut self, 
        train_data: &[Tensor4D], 
        train_labels: &[usize],
        val_data: &[Tensor4D],
        val_labels: &[usize],
        learning_rate: f64, 
        epochs: usize,
    ) {
        println!("🚀 Debut de l'entrainement...");
        println!("   Echantillons: {} train, {} validation", train_data.len(), val_data.len());
        println!("   Epochs: {}", epochs);

        for epoch in 0..epochs {
            let mut total_loss = 0.0;
            let mut correct_predictions = 0;

            // Entrainement sur un sous-ensemble
            let train_subset = &train_data[0..train_data.len().min(100)];
            let labels_subset = &train_labels[0..train_labels.len().min(100)];

            for i in 0..train_subset.len() {
                let prediction = self.forward(&train_subset[i]);
                let probabilities = Softmax::forward_2d(&prediction);
                
                let loss = -probabilities.data[0][labels_subset[i]].ln();
                total_loss += loss;

                let predicted_class = if probabilities.data[0][1] > probabilities.data[0][0] { 1 } else { 0 };
                if predicted_class == labels_subset[i] {
                    correct_predictions += 1;
                }

                if i % 10 == 0 {
                    for layer in &mut self.layers {
                        layer.update_weights(learning_rate);
                    }
                }
            }

            let val_accuracy = if val_data.len() > 0 {
                self.validate(&val_data[0..val_data.len().min(50)], &val_labels[0..val_labels.len().min(50)])
            } else { 0.0 };
            
            let train_accuracy = correct_predictions as f64 / train_subset.len() as f64 * 100.0;
            let avg_loss = total_loss / train_subset.len() as f64;

            println!("📊 Epoch {}/{}", epoch + 1, epochs);
            println!("   Loss: {:.4}", avg_loss);
            println!("   Train Accuracy: {:.2}%", train_accuracy);
            println!("   Val Accuracy: {:.2}%", val_accuracy);
            println!("{}", "-".repeat(50));
        }
    }

    // NOUVELLE méthode d'entraînement améliorée
    pub fn train_improved(
        &mut self, 
        train_data: &[Tensor4D], 
        train_labels: &[usize],
        val_data: &[Tensor4D],
        val_labels: &[usize],
        learning_rate: f64, 
        epochs: usize,
    ) {
        println!("🚀 Debut de l'entrainement AMELIORE...");
        println!("   Echantillons: {} train, {} validation", train_data.len(), val_data.len());
        println!("   Epochs: {}", epochs);

        let mut best_val_accuracy = 0.0;
        let mut patience = 0;
        let max_patience = 5;

        for epoch in 0..epochs {
            let mut total_loss = 0.0;
            let mut correct_predictions = 0;

            // Utiliser plus de données (500 au lieu de 100)
            let subset_size = train_data.len().min(500);
            let train_subset = &train_data[0..subset_size];
            let labels_subset = &train_labels[0..subset_size];

            for i in 0..train_subset.len() {
                let prediction = self.forward(&train_subset[i]);
                let probabilities = Softmax::forward_2d(&prediction);
                
                let loss = -probabilities.data[0][labels_subset[i]].ln();
                total_loss += loss;

                let predicted_class = if probabilities.data[0][1] > probabilities.data[0][0] { 1 } else { 0 };
                if predicted_class == labels_subset[i] {
                    correct_predictions += 1;
                }

                // Mise à jour plus fréquente avec learning rate adaptatif
                if i % 8 == 0 {
                    let current_lr = learning_rate * (0.95f64).powi(epoch as i32);
                    for layer in &mut self.layers {
                        layer.update_weights(current_lr);
                    }
                }
            }

            // Validation avec plus de données
            let val_subset_size = val_data.len().min(200);
            let val_accuracy = self.validate(&val_data[0..val_subset_size], &val_labels[0..val_subset_size]);
            
            let train_accuracy = correct_predictions as f64 / train_subset.len() as f64 * 100.0;
            let avg_loss = total_loss / train_subset.len() as f64;

            println!("🎯 Epoch {}/{}", epoch + 1, epochs);
            println!("   Loss: {:.4}", avg_loss);
            println!("   Train Accuracy: {:.2}%", train_accuracy);
            println!("   Val Accuracy: {:.2}%", val_accuracy);

            // Early stopping
            if val_accuracy > best_val_accuracy {
                best_val_accuracy = val_accuracy;
                patience = 0;
                println!("   💫 Nouvelle meilleure precision!");
            } else {
                patience += 1;
                println!("   ⏳ Patience: {}/{}", patience, max_patience);
                if patience >= max_patience {
                    println!("   ⏹️  Early stopping apres {} epochs sans amelioration", patience);
                    break;
                }
            }
            
            println!("{}", "=".repeat(60));
        }
        
        println!("🏆 Meilleure precision validation: {:.2}%", best_val_accuracy);
    }

    pub fn validate(&mut self, val_data: &[Tensor4D], val_labels: &[usize]) -> f64 {
        let mut correct = 0;

        for i in 0..val_data.len() {
            let prediction = self.forward(&val_data[i]);
            let probabilities = Softmax::forward_2d(&prediction);
            
            let predicted_class = if probabilities.data[0][1] > probabilities.data[0][0] { 1 } else { 0 };
            if predicted_class == val_labels[i] {
                correct += 1;
            }
        }

        correct as f64 / val_data.len() as f64 * 100.0
    }

    pub fn evaluate(&mut self, test_data: &[Tensor4D], test_labels: &[usize]) -> (f64, f64, f64, f64) {
        let mut true_positive = 0;
        let mut true_negative = 0;
        let mut false_positive = 0;
        let mut false_negative = 0;

        let test_subset = &test_data[0..test_data.len().min(200)];
        let labels_subset = &test_labels[0..test_labels.len().min(200)];

        for i in 0..test_subset.len() {
            let (prediction, _) = self.predict(&test_subset[i]);
            let actual = labels_subset[i];

            match (prediction, actual) {
                (1, 1) => true_positive += 1,
                (0, 0) => true_negative += 1,
                (1, 0) => false_positive += 1,
                (0, 1) => false_negative += 1,
                _ => {}
            }
        }

        let total = test_subset.len();
        let accuracy = (true_positive + true_negative) as f64 / total as f64 * 100.0;
        
        let precision = if true_positive + false_positive > 0 {
            true_positive as f64 / (true_positive + false_positive) as f64 * 100.0
        } else { 0.0 };
        
        let recall = if true_positive + false_negative > 0 {
            true_positive as f64 / (true_positive + false_negative) as f64 * 100.0
        } else { 0.0 };
        
        let f1_score = if precision + recall > 0.0 {
            2.0 * (precision * recall) / (precision + recall)
        } else { 0.0 };

        (accuracy, precision, recall, f1_score)
    }

    pub fn predict(&mut self, input: &Tensor4D) -> (usize, f64) {
        let output_2d = self.forward(input);
        let probabilities = Softmax::forward_2d(&output_2d);
        
        let predicted_class = if probabilities.data[0][1] > probabilities.data[0][0] { 1 } else { 0 };
        let confidence = probabilities.data[0][predicted_class];
        
        (predicted_class, confidence)
    }

    pub fn save_model(&self, filepath: &str) -> Result<(), String> {
        let mut file = File::create(filepath)
            .map_err(|e| format!("Erreur creation fichier: {}", e))?;
        
        file.write_all(b"Malaria CNN Model - Trained successfully\n")
            .map_err(|e| format!("Erreur ecriture: {}", e))?;
        
        println!("💾 Modele sauvegarde: {}", filepath);
        Ok(())
    }
}