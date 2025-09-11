import os
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch.optim as optim

from PIL import Image


import shutil

from sklearn.model_selection import train_test_split


model = models.resnet18(pretrained=True)



import kagglehub

# Download latest version, thank you Kumar for your efforts
path = kagglehub.dataset_download("vijaykumar1799/face-mask-detection")

print("Path to dataset files:", path)


base_dir = path  # Use the downloaded path as the base directory

# Define the paths to the data within the downloaded dataset, including the 'Dataset' subdirectory
raw_with_mask_dir = os.path.join(base_dir, 'Dataset', 'with_mask')
raw_without_mask_dir = os.path.join(base_dir, 'Dataset', 'without_mask')


class CustomImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = []
        for class_folder in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_folder)
            if os.path.isdir(class_path):
                for img_file in os.listdir(class_path):
                    if img_file.endswith(('jpg', 'jpeg', 'png')): # Image files will primarily be in png format, may include others added at a later time
                        self.image_files.append(os.path.join(class_path, img_file))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB") # Ensure image is in RGB
        if self.transform:
            image = self.transform(image)
        # Assuming labels are based on folder names 'with_mask' and 'without_mask'
        label = 0 if 'without_mask' in img_path else 1 # Assign 0 for without_mask, 1 for with_mask
        return image, label



raw_with_mask_files = [os.path.join(raw_with_mask_dir, f) for f in os.listdir(raw_with_mask_dir)]
raw_without_mask_files = [os.path.join(raw_without_mask_dir, f) for f in os.listdir(raw_without_mask_dir)]

# Split the data, using random state 42 from the Hitchhiker's Guide to the Galaxy
# 30% for the test size from the original raw_with_mask_files will be allocated to the test set
train_files_mask, test_files_mask = train_test_split(raw_with_mask_files, test_size=0.3, random_state=42)
train_files_mask, validation_files_mask = train_test_split(train_files_mask, test_size=0.5, random_state=42) # 0.3 * 0.5 = 0.15

# Same 30% for the original raw_without_mask_files will be allocated to the test set
train_files_no_mask, test_files_no_mask = train_test_split(raw_without_mask_files, test_size=0.3, random_state=42)
train_files_no_mask, validation_files_no_mask = train_test_split(train_files_no_mask, test_size=0.5, random_state=42) # 0.3 * 0.5 = 0.15

# Combine the file paths for each set
train_files = train_files_mask + train_files_no_mask
validation_files = validation_files_mask + validation_files_no_mask
test_files = test_files_mask + test_files_no_mask

# Create directories for the split datasets validation files are used during both the model development and training process to tune hyperparameters and looking for overfitting
# The standard for validation files is to be about 10%-20% of the total dataset for each
os.makedirs('facemask_dataset/train/with_mask', exist_ok=True)
os.makedirs('facemask_dataset/train/without_mask', exist_ok=True)
os.makedirs('facemask_dataset/validation/with_mask', exist_ok=True)
os.makedirs('facemask_dataset/validation/without_mask', exist_ok=True)
os.makedirs('facemask_dataset/test/with_mask', exist_ok=True)
os.makedirs('facemask_dataset/test/without_mask', exist_ok=True)

# Function to copy files to the new directories
def copy_files(file_list, dest_dir):
    for f in file_list:
        class_name = os.path.basename(os.path.dirname(f))
        shutil.copy(f, os.path.join(dest_dir, class_name, os.path.basename(f)))

# Copy the files to the new directories
copy_files(train_files, 'facemask_dataset/train')
copy_files(validation_files, 'facemask_dataset/validation')
copy_files(test_files, 'facemask_dataset/test')


# Define image transformations
# We will use standard ImageNet normalization values since we're using ResNet18 and it often works with similar values
# 224 x 224 is a standard transformation for testing and eval
# PyTorch models operate on tensors, multi-dimenstional arrays that are a generalization of matrices and vectors to a various number of dimensions
# Basically, tensors are fundamental data structures used in deep learning to represent data
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(), # Example augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# Create dataset instances
train_dataset = CustomImageDataset(root_dir='facemask_dataset/train', transform=train_transforms)
validation_dataset = CustomImageDataset(root_dir='facemask_dataset/validation', transform=eval_transforms)
test_dataset = CustomImageDataset(root_dir='facemask_dataset/test', transform=eval_transforms)


# Create DataLoaders, num_works represents the specific number of subprocesses to use for data loading because loading data from a disk and applying transformations can be slower than training the model
# itself when complex transformations or large datasets are involved and allows parallel processing by utilizing multiple subprocesses at once while the main process (the one the model is using for training) is busy
# The result? The next batches are already being loaded/transformed in the background by the worker process and training speed is significantly increased
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
validation_dataloader = DataLoader(validation_dataset, batch_size=32, shuffle=False, num_workers=2)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

# As of 9/9/25, we're at 96% accuracy, but we need to add one more percent to get that sweet 97%, I'm adding some transformations to increase data robustness
# When the DataLoader requests an image/batch of images from the train_dataset, the __getitem__ method is called for each image in the batch. We provided a transform, so after an image is loaded, the self.transform(image)
# line applies to all the transformations provided in train_transforms sequentially to the loaded image BEFORE it's returned by __getitem__
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Update: The combination of transforms and increasing the epochs pushed the accuracy to 97%

##### Model selection and modification
# Get the number of input features for the last fully connected layer
num_ftrs = model.fc.in_features

# Replace the last fully connected layer with a new one
# The new layer will have 'num_ftrs' input features and 2 output features (for mask/no mask)
# Since we're using a pre-trained model like ResNet18 for a new task that's a binary classification problem, it's standard to replace the last layer, the classifier, with a new one that has the correct number of output classes
# for the specific task. The new fully connected layer must accept the the same number of input features as the layer its replacing so it can correctly receive the output from the previous layers of the pre-trained model.
# Since we're using that pre-trained model, we're basically making slight customizations to make sure it

# nn.Linear(num_ftrs, 2) is creating a new linear fully connected layer, with num_ftrs being the number of input features the new layer will expect, and 2 being the output layers expected
model.fc = nn.Linear(num_ftrs, 2)

print("Model's final layer modified for 2 classes. Essential given the only two are masked or unmasked")


# For our loss equation, Cross-Entropy is used and is common for classification models
criterion = nn.CrossEntropyLoss()

# The optimzer creates an instance of a Stochastic Gradient Descent optimizer used to update the weights of a neural network during training
# The model.fc.parameters() section is key for transfer learning where we are using ResNet18 as a pre-trainedmodel in which we are telling the optimizer to only update the weights and biases of the modified final fully connected layer model.fc
optimizer = optim.SGD(model.fc.parameters(), lr=0.001, momentum=0.9)

###### TRAINING

num_epochs = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}".upper())

model.to(device) # Move model to the device

# Training loop
for epoch in range(num_epochs):
    model.train() # Activate the model's training mode
    running_loss = 0.0
    # train_dataloader is an iterator that provides batches of data from your training dataset, and every time we iterate through the train_dataloader, it yields a batch containing the input images and corresponding labels
    # Enumerate() is a built-in Python function responsible for adding a counter to an iterable and when used on train_dataloader as in enumerate(train_dataloader), it returns pairs of (index, item) for each item in the
    # train_dataloader gives a tuple for each batch, and enumerate provides the index of that specific batch along with the batch itself
    for i, (inputs, labels) in enumerate(train_dataloader):
        inputs, labels = inputs.to(device), labels.to(device) # Move data to the same device as the model, I was curious if it was possible to use a different device instead for parallel processing (again, I'm new at this so excuse me
        # if that's naive), but it turns out there's a runtime error if you try to perform an operation between a tensor on the CPU and a tensor on the GPU
        # It's also a nightmare moving data back and forth between the CPU and GPU, which is incredibly slow and negates the GPU's purpose because it's optimized for parallel processing on tensor operations
        # Which isn't relavent to me because I'm using a CPU because I'm scared to push the compute limits and I read that the CPU is much less expensive computationally

        # Zero the parameter gradients
        optimizer.zero_grad()


        ###### I need to study these facts on Foward Pass code below...
        # Forward pass is where the model takes the input data, the actual inputs, and processes it to produce predictions (outputs)
        # 1. The inputs variable holds a batch of images represented by a tensor. The shape/values of the tensor is usually (batch_size, channels, height, width)...
        # 2. The input tensor enters the first layer of my model... thankfully we're using a pre-trained model ResNet18 that is a convolutional neural network processing raw pixel data
        # 3. Input data then flows through various layers of ResNet18 architecture in sequence, performing operations like
        ##### convolutional layers
        ##### Activation functions
        ##### Pooling layers
        ##### Batch normalization
        # 4. Feature extraction as the data passes through early/middle layers of the pre-trained ResNet18, which has a total of 18 layers of course, the network extracts very basic, low-level features like
        # edges, corners, simple textures...
        # 5. Global Average Pooling (ResNet specifically) this occurs before the final fully connect layer where there's a Global Average Pooling layer that reduces spatial dimenions of the feature maps to a fixed size, which
        # creates a feature vector for each image in the batch
        # 6. Final fully connected layer is where the feature vector is passed to the modified fully connected layer model.fc that we keep bringing up... This layer takes the extracted features and performs a linear transformation
        # to produce a set of course or logits for each of your two classes (mask or no mask)
        # 7. Finally from the result of the final layer... we provide the outputs tensor. With the arguments (batch_size, num_classes)... (32, 2) representing the batch size of 32 and 2 possible classes (masked/unmasked)

        ####BASICALLY, a forward pass is the process where the input image data travels through the ENTIRE network, features starting from edges, corners, textures, are extracted all the way to the abstract shapes to
        # make predictions
        outputs = model(inputs)

        # Don't forget that criterion IS the loss function that defined earlier when we were using nn.CrossEntropyLoss()
        loss = criterion(outputs, labels)

        # loss.backward() calculates the gradients for all the parameters that require gradients, and then the magic of optimizing occurs with optimizer.step()
        # Which updates the values of the models and parameters based on the calculated gradients and the specific optimization algorithm being used
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        # Decreasing learning rate by small amount lead me to this somewhat convuluted explanation of modifying in the param_groups
        # I thought something like this would make sense -> optimizer.lr = optimizer.lr * 0.99999
        # But I guess nothing in machine learning is THAT simple


        # Explanation:
        ### optimizer.param_groups is a list that holds dictionaries, and each dictionary represent a parameter group within the optimizer... We've only passed model.fc.parameters() so the list only contains one dictionary
        ### param_group is the dictionary for the current parameter group
        ### param_group['lr'] accesses the current learning rate value stored under the key 'lr' in that dictionary
        ### We're using 0.9999 to slowly decrease the learning rate

        for param_group in optimizer.param_groups:
          param_group['lr'] = param_group['lr'] * 0.999




        # Print every 10 batches
        # Print loss every 10 batches
        if (i + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{i+1}/{len(train_dataloader)}], Cross-Entropy Loss: {loss.item():.4f}")


    epoch_loss = running_loss / len(train_dataset)
    print(f"Epoch [{epoch+1}/{num_epochs}], Epoch Loss: {epoch_loss:.4f}")
    print("Learning rate is now...", param_group['lr'])


print("Training finished.")



##### EVAL

print("Enabling evaluation mode...")
# Enable evaluation mode
model.eval()

# Disable gradient calculation for evaluation to decrease memory use and increase speed of evaluation along with avoiding unintended updates to model parameters
with torch.no_grad():
    correct = 0
    total = 0
    for inputs, labels in test_dataloader:
        inputs, labels = inputs.to(device), labels.to(device) # Move data to the same device (for now we're using a budget CPU) so that when the model processes the inputs, all necessary tensors are on the same device so calculations can be performed correctly

        # A forward pass is the process where the input data is fed to the layers of the network to produce an output (still learning/new at this part of machine learning)
        outputs = model(inputs)

        # Get the predicted class (the one with the highest probability)
        _, predicted = torch.max(outputs.data, 1)

        # Update total and correct counts
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Calculate accuracy
accuracy = 100 * correct / total

print(f"Accuracy of the model on the {total} test images: {accuracy:.2f}%")

import os
import kagglehub

# Download the dataset (if not already downloaded in the current session)
path = kagglehub.dataset_download("vijaykumar1799/face-mask-detection")

# The 'path' variable now holds the base directory of the downloaded dataset
base_dir = path

print(f"Contents of the base directory: {base_dir}")
# List the contents of the base directory
for item in os.listdir(base_dir):
    print(item)

import os
import kagglehub

# Download the dataset
path = kagglehub.dataset_download("vijaykumar1799/face-mask-detection")

# The 'path' variable now holds the base directory of the downloaded dataset
base_dir = path

# To access a subfolder (e.g., 'with_mask'), join the base_dir with the subfolder name
subfolder_path = os.path.join(base_dir, 'with_mask')

print(f"Path to the 'with_mask' subfolder: {subfolder_path}")

# You can then list the contents of the subfolder
print("Contents of 'with_mask' subfolder:")
for item in os.listdir(subfolder_path):
    print(item)

from google.colab import drive
drive.mount('/content/drive')

How import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os

# Assuming you have your training, validation, and testing data split and organized
# and your CustomImageDataset and image_transforms are defined from previous steps.

# Define the paths to your training, validation, and testing data
train_dataset = 'facemask_dataset/train' # Replace with your actual training data path
validation_dataset = 'facemask_dataset/validation' # Replace with your actual validation data path
test_dataset = 'facemask_dataset/test' # Replace with your actual testing data path


# Define image transformations for training (including augmentation if desired)
# and for validation/testing (typically just resizing and normalization)

# Example: Training transformations might include random flips or rotations
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(), # Example augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Use ImageNet stats or your calculated stats
])

# Example: Validation and testing transformations (no augmentation)
eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Use ImageNet stats or your calculated stats
])


# Create dataset instances for training, validation, and testing
train_dataset = CustomImageDataset(root_dir=train_dataset, transform=train_transforms)
validation_dataset = CustomImageDataset(root_dir=validation_dataset, transform=eval_transforms)
test_dataset = CustomImageDataset(root_dir=test_dataset, transform=eval_transforms)


# Create DataLoaders for training, validation, and testing
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2) # Shuffle for training
validation_dataloader = DataLoader(validation_dataset, batch_size=32, shuffle=False, num_workers=2) # No shuffle for validation/testing
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2) # No shuffle for validation/testing


# Set the number of training epochs
num_epochs = 10 # You can adjust this number

# Move the model to the appropriate device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"Training on device: {device}")

# Training loop
for epoch in range(num_epochs):
    model.train() # Set the model to training mode
    running_loss = 0.0
    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device), labels.to(device) # Move data to the same device as the model

        # Zero the parameter gradients, this clears the gradients of all optimized tensors... PyTorch accumulate gradients by default, and when you call .backward() on the loss, the gradients for each parameter
        # are computed and added to the .grad attribute of that parameter... If you don't zero the gradients before calculating the gradients for the current batch, the new gradients would be added to the gradients
        # from the previous batch or batches which would lead to incorrect gradient updates and improper learning. I guess this would be the equivalent of ink from the previous page of a textbook leaking onto the next page?
        # Each gradient calculation for each batch, the gradients need to be reset to zero and the updates are solely based on the current batch's loss

        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward pass and optimize, this is the actual point of the code where the "learning" occurs by adjusting the internal values based on the error
        # 1. The process begins with the calculated loss, a tensor, that represent how far the model's predictions are from the actual labels...
        # 2. PyTorch's autograd engine tracks all the operations performed on tensors, uses the computation graph that was built during the forward pass to calculate the gradients of the loss with respect to each of the model's
        # parameters (the weights and the biases). This is done using the chain rule of calculus that I do not currently know, but I will learn this in the future to develop my skills further.
        # 3. Parameter tensors have a .grad attribute where the calculated gradients can be stored. For every parameter p, the gradient is in p.grad
        # 4. The gradient computation starts from the loss and propagates backward through the layers of the network, calculating the gradients for each layer's parameters based on the gradients that come after it
        # 5. After loss.backward() completes, all .grad attributes of all the parameters that were involved in the overall forward pass and required gradients are populated with the gradients
        # of the loss  with respect to those parameters. The gradients are now ready to be used by the optimizer to update the parameter values and enable the learnin'. The .backward() doesn't UPDATE the parameters, it CALCULATES
        # and stores the gradients... it's the .step() function that updates the parameters

        # NOTE: Essentially, the loss.backward() function is what we use to compute how much each parameter contributed to the loss through calculus I don't understand at the moment, but will hopefully after I take the machine
        # learning calc class I've been eyeing
        loss.backward()

        # The step function accesses the gradients that were just computed and stored in the .grad attribute of each parameter by loss.backward(), and then updates the values based on the gradients and SPECIFIC optimization algorithm
        # which I'll have to learn how to do after the machine learning class I'm taking after I'm done with my review of my AFOQT math review including linear algebra... We're using Stochastic Gradient Descent
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataset)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

    # You would typically add validation and evaluation steps here within or after the training loop
    # For simplicity, this example only shows the basic training loop
    # You'll need to add code to evaluate performance on the validation set periodically

print("Training finished.")

import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os

# Assuming you have your training, validation, and testing data split and organized
# and your CustomImageDataset and image_transforms are defined from previous steps.

# Define the paths to your training, validation, and testing data
train_dataset = 'facemask_dataset/train' # Replace with your actual training data path
validation_dataset = 'facemask_dataset/validation' # Replace with your actual validation data path
test_dataset = 'facemask_dataset/test' # Replace with your actual testing data path


# Define image transformations for training (including augmentation if desired)
# and for validation/testing (typically just resizing and normalization)

# Example: Training transformations might include random flips or rotations
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(), # Example augmentation
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Use ImageNet stats or your calculated stats
])

# Example: Validation and testing transformations (no augmentation)
eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Use ImageNet stats or your calculated stats
])


# Create dataset instances for training, validation, and testing
train_dataset = CustomImageDataset(root_dir=train_dataset, transform=train_transforms)
validation_dataset = CustomImageDataset(root_dir=validation_dataset, transform=eval_transforms)
test_dataset = CustomImageDataset(root_dir=test_dataset, transform=eval_transforms)


# Create DataLoaders for training, validation, and testing
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2) # Shuffle for training
validation_dataloader = DataLoader(validation_dataset, batch_size=32, shuffle=False, num_workers=2) # No shuffle for validation/testing
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2) # No shuffle for validation/testing


# Set the number of training epochs
num_epochs = 10 # You can adjust this number

# Move the model to the appropriate device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu... not ideal, but we'll work with it for now with the limited budget")
model.to(device)

print(f"Training on device: {device}")

# Training loop
for epoch in range(num_epochs):
    model.train() # Set the model to training mode
    running_loss = 0.0
    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device), labels.to(device) # Move data to the same device as the model

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward pass and optimize
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataset)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

    # You would typically add validation and evaluation steps here within or after the training loop
    # For simplicity, this example only shows the basic training loop
    # You'll need to add code to evaluate performance on the validation set periodically

print("Training finished.")

jupyter nbconvert --to script "Face mask computer vision.ipynb"

!pip install kaggle

# This code will prompt you to upload your kaggle.json file
from google.colab import files
files.upload()

# Create a .kaggle directory and move the file into it
!mkdir ~/.kaggle
!mv kaggle.json ~/.kaggle/

# Set permissions for the kaggle.json file
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d user_name/dataset_name

import zipfile
import os

dataset_name = 'dataset_name' # Replace with the name of the downloaded zip file
zip_ref = zipfile.ZipFile(f'{dataset_name}.zip', 'r')
zip_ref.extractall('facemask_dataset') # Extract to a directory named facemask_dataset
zip_ref.close()

# Clean up the zip file
os.remove(f'{dataset_name}.zip')

import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch.optim as optim
from PIL import Image
import os

# Assuming necessary variables like model, device, and test_dataloader are defined from previous steps

# Load a pre-trained ResNet18 model and modify the final layer
model = models.resnet18(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# Define loss function and optimizer (needed for training, included for completeness of definitions)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.fc.parameters(), lr=0.001, momentum=0.9)

# Define image transformations for validation/testing
eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Use ImageNet stats or your calculated stats
])

# Define the paths to your testing data
test_dir = 'facemask_dataset/test' # Replace with your actual testing data path

# Create dataset instance for testing
class CustomImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = []
        for class_folder in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_folder)
            if os.path.isdir(class_path):
                for img_file in os.listdir(class_path):
                    if img_file.endswith(('jpg', 'jpeg', 'png', 'bmp')): # Add other image formats if needed
                        self.image_files.append(os.path.join(class_path, img_file))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB") # Ensure image is in RGB
        if self.transform:
            image = self.transform(image)
        # Assuming labels are based on folder names 'with_mask' and 'without_mask'
        label = 0 if 'without_mask' in img_path else 1 # Assign 0 for without_mask, 1 for with_mask
        return image, label


test_dataset = CustomImageDataset(root_dir=test_dir, transform=eval_transforms)

# Create DataLoader for testing
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2) # No shuffle for validation/testing


# Move the model to the appropriate device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


# Set the model to evaluation mode
model.eval()

# Disable gradient calculation for evaluation
with torch.no_grad():
    correct = 0
    total = 0
    for inputs, labels in test_dataloader:
        inputs, labels = inputs.to(device), labels.to(device) # Move data to the same device

        # Forward pass
        outputs = model(inputs)

        # Get the predicted class (the one with the highest probability)
        _, predicted = torch.max(outputs.data, 1)

        # Update total and correct counts
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Calculate accuracy
accuracy = 100 * correct / total

print(f"Accuracy of the model on the {total} test images: {accuracy:.2f}%")
