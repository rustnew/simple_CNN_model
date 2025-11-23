use crate::model::tensor::Tensor4D;
use image::GenericImageView;
use std::fs;
use std::path::Path;

pub struct MalariaDataLoader {
    pub image_size: (usize, usize),
}

impl MalariaDataLoader {
    pub fn new(image_width: usize, image_height: usize) -> Self {
        MalariaDataLoader {
            image_size: (image_width, image_height),
        }
    }

    pub fn load_dataset(&self) -> Result<(Vec<Tensor4D>, Vec<usize>), String> {
        let parasitized_path = Path::new("data/Parasitized");
        let uninfected_path = Path::new("data/Uninfected");

        if !parasitized_path.exists() || !uninfected_path.exists() {
            return Err("Dossiers Parasitized ou Uninfected manquants".to_string());
        }

        let mut images = Vec::new();
        let mut labels = Vec::new();

        println!("📥 Chargement des images infectées...");
        self.load_images_from_dir(&parasitized_path, 1, &mut images, &mut labels)?;
        
        println!("📥 Chargement des images saines...");
        self.load_images_from_dir(&uninfected_path, 0, &mut images, &mut labels)?;

        println!("✅ {} images chargées ({} infectées, {} saines)", 
                 images.len(), 
                 labels.iter().filter(|&&x| x == 1).count(),
                 labels.iter().filter(|&&x| x == 0).count());

        Ok((images, labels))
    }

    fn load_images_from_dir(
        &self,
        dir_path: &Path,
        label: usize,
        images: &mut Vec<Tensor4D>,
        labels: &mut Vec<usize>,
    ) -> Result<(), String> {
        let entries = fs::read_dir(dir_path)
            .map_err(|e| format!("Erreur lecture dossier {:?}: {}", dir_path, e))?;

        let mut count = 0;
        for entry in entries {
            let entry = entry.map_err(|e| format!("Erreur entrée: {}", e))?;
            let path = entry.path();

            if path.extension().map_or(false, |ext| {
                ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "tif"
            }) {
                match self.load_and_preprocess_image(&path) {
                    Ok(tensor) => {
                        images.push(tensor);
                        labels.push(label);
                        count += 1;
                    }
                    Err(e) => {
                        eprintln!("⚠️  Erreur image {:?}: {}", path, e);
                    }
                }
            }

            // Limite pour éviter la surcharge mémoire
            if count >= 400 {
                println!("   Limité à 2000 images par classe");
                break;
            }
        }

        println!("   ✅ {} images chargées", count);
        Ok(())
    }

    fn load_and_preprocess_image(&self, image_path: &Path) -> Result<Tensor4D, String> {
        let img = image::open(image_path)
            .map_err(|e| format!("Erreur ouverture image {:?}: {}", image_path, e))?;

        // Redimensionner l'image
        let resized = img.resize_exact(
            self.image_size.0 as u32,
            self.image_size.1 as u32,
            image::imageops::FilterType::Lanczos3,
        );

        // Convertir en niveaux de gris et normaliser
        let mut image_data = Vec::new();
        for y in 0..self.image_size.1 {
            for x in 0..self.image_size.0 {
                let pixel = resized.get_pixel(x as u32, y as u32);
                // Conversion RGB en niveaux de gris et normalisation [0,1]
                let gray = (pixel[0] as f64 * 0.289 + pixel[1] as f64 * 0.587 + pixel[2] as f64 * 0.114) / 255.0;
                image_data.push(gray);
            }
        }

        // Créer le tensor (batch_size=1, channels=1, height, width)
        Ok(Tensor4D::from_vec(
            image_data,
            (1, 1, self.image_size.1, self.image_size.0),
        ))
    }

    pub fn split_dataset(
        &self, 
        images: Vec<Tensor4D>, 
        labels: Vec<usize>, 
        train_ratio: f64
    ) -> ((Vec<Tensor4D>, Vec<usize>), (Vec<Tensor4D>, Vec<usize>)) {
        let total = images.len();
        let train_size = (total as f64 * train_ratio) as usize;

        let mut train_images = Vec::new();
        let mut train_labels = Vec::new();
        let mut test_images = Vec::new();
        let mut test_labels = Vec::new();

        // Mélanger les données
        let mut indices: Vec<usize> = (0..total).collect();
        self.shuffle_indices(&mut indices);

        for (i, &idx) in indices.iter().enumerate() {
            if i < train_size {
                train_images.push(images[idx].clone());
                train_labels.push(labels[idx]);
            } else {
                test_images.push(images[idx].clone());
                test_labels.push(labels[idx]);
            }
        }

        println!("📊 Dataset split: {} train, {} test", train_images.len(), test_images.len());
        ((train_images, train_labels), (test_images, test_labels))
    }

    fn shuffle_indices(&self, indices: &mut [usize]) {
        use rand::seq::SliceRandom;
        use rand::rng;
        indices.shuffle(&mut rng());
    }
}