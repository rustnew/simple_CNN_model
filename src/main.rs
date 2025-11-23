
mod model;
mod data_loader;

use crate::model::model::MalariaCNN;
use data_loader::MalariaDataLoader;

// Dans main.rs - version ultra simple
fn main() {
    println!("🦠 Test CNN Malaria");
    
    // Configuration minimale
    let image_width = 64;
    let image_height = 64;
    let epochs = 20;
fn main() {
    println!("🦠 Test CNN Malaria");
    
    // Configuration minimale
    let image_width = 64;
    let image_height = 64;
    let epochs = 5;
    let learning_rate = 0.01;

    println!("📥 Chargement donnees...");
    let data_loader = MalariaDataLoader::new(image_width, image_height);
    
    let (all_images, all_labels) = data_loader.load_dataset().unwrap();
    let ((train_images, train_labels), (val_images, val_labels)) = 
        data_loader.split_dataset(all_images, all_labels, 0.8);

    println!("🛠️  Creation modele...");
    let mut model = MalariaCNN::new(image_width, image_height);

    println!("🚀 Entrainement...");
    model.train(
        &train_images[0..50],  // Seulement 50 échantillons
        &train_labels[0..50], 
        &val_images[0..20], 
        &val_labels[0..20],
        learning_rate, 
        epochs,
    );

    println!("✅ Test termine!");
}
    let learning_rate = 0.01;

    println!("📥 Chargement donnees...");
    let data_loader = MalariaDataLoader::new(image_width, image_height);
    
    let (all_images, all_labels) = data_loader.load_dataset().unwrap();
    let ((train_images, train_labels), (val_images, val_labels)) = 
        data_loader.split_dataset(all_images, all_labels, 0.8);

    println!("🛠️  Creation modele...");
    let mut model = MalariaCNN::new(image_width, image_height);

    println!("🚀 Entrainement...");
    model.train(
        &train_images[0..50],  // Seulement 50 échantillons
        &train_labels[0..50], 
        &val_images[0..20], 
        &val_labels[0..20],
        learning_rate, 
        epochs,
    );

    println!("✅ Test termine!");
}