# Features:
# - Load pre-trained image-to-text model
# - Analyze image and generate description
# - Print results

from transformers import pipeline

# Create pipeline for image-to-text conversion
# We use Salesforce's BLIP model which is trained for image captioning
image_analyzer = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")

def analyze_image(image_path):
    # Process an image and return description
    # Takes image file path as input, returns generated text description
    
    # Execute the model on the image
    # The pipeline returns a list with results
    result = image_analyzer(image_path)
    
    # Return the first (and only) result
    # The 'generated_text' contains the image description
    return result[0]['generated_text']

# Main execution section of the program
# Analyze the photo.jpg image located in the data folder
image_description = analyze_image("data/photo.jpg")

# Print the result with explanatory message
print(f"Image contains: {image_description}")


