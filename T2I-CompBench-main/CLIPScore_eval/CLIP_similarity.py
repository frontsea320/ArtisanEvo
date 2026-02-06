# image and text similarity
# ref https://github.com/openai/CLIP
import os
import torch
import clip
from PIL import Image
import spacy
nlp=spacy.load('en_core_web_sm')

import json
import argparse
from tqdm import tqdm



device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outpath",
        type=str,
        default=None,
        required=True,
        help="Path to read samples and output scores"
    )
    parser.add_argument(
        "--complex",
        type=bool,
        default=False,
        help="To evaluate on samples in complex category or not"
    )
    parser.add_argument(
        "--dataset_file",
        type=str,
        default=None,
        required=True,
        help="Path to dataset JSON"
    )
    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    outpath=args.outpath
    
    # Load dataset
    with open(args.dataset_file, 'r') as f:
        dataset_db = json.load(f)

    image_folder=os.path.join(outpath,'samples')
    file_names = os.listdir(image_folder)
    # Filter only images
    file_names = [f for f in file_names if f.endswith(('.png', '.jpg', '.jpeg')) and '_' in f]
    file_names.sort(key=lambda x: int(x.split("_")[-1].split('.')[0]))  # sort

    cnt = 0
    total = []

    # [OPTIMIZATION] Batch processing using DataLoader
    class CLIPDataset(torch.utils.data.Dataset):
        def __init__(self, file_names, image_folder, dataset_db, preprocess, complex_mode=False):
            self.file_names = file_names
            self.image_folder = image_folder
            self.dataset_db = dataset_db
            self.preprocess = preprocess
            self.complex_mode = complex_mode

        def __len__(self):
            return len(self.file_names)

        def __getitem__(self, idx):
            file_name = self.file_names[idx]
            image_path = os.path.join(self.image_folder, file_name)
            
            # Load and preprocess image
            image = self.preprocess(Image.open(image_path))
            
            # Prepare text
            fname_prompt = file_name.split("_")[0]
            prompt = fname_prompt
            if fname_prompt in self.dataset_db:
                 prompt = fname_prompt
            else:
                 for k in self.dataset_db:
                     if k.strip().lower() == fname_prompt.strip().lower():
                         prompt = k
                         break
            
            if self.complex_mode:
                doc = nlp(prompt)
                prompt = ' '.join([token.text for token in doc if token.pos_ != 'ADJ'])

            # Tokenize text
            text_token = clip.tokenize(prompt, truncate=True).squeeze() # truncate to fit 77 context
            
            return image, text_token, file_name

    dataset = CLIPDataset(file_names, image_folder, dataset_db, preprocess, args.complex)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, num_workers=4, shuffle=False)

    print(f"Starting batched CLIP evaluation on {len(dataset)} images...")
    
    with torch.no_grad():
        for images, texts, matches in tqdm(dataloader):
            images = images.to(device)
            texts = texts.to(device)
            
            # Encode features
            image_features = model.encode_image(images)
            text_features = model.encode_text(texts)
            
            # Normalize
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            
            # Calculate cosine similarity (batch-wise dot product)
            # shape: (batch_size, feature_dim)
            sims = (image_features * text_features).sum(dim=1).cpu().tolist()
            
            total.extend(sims)


    #save
    sim_dict=[]
    for i in range(len(total)):
        tmp={}
        tmp['question_id']=i
        tmp["answer"] = total[i]
        sim_dict.append(tmp)


    json_file = json.dumps(sim_dict)
    savepath = os.path.join(outpath,"annotation_clip") #todo
    os.makedirs(savepath, exist_ok=True)
    with open(f'{savepath}/vqa_result.json', 'w') as f:
        f.write(json_file)
    print(f"save to {savepath}")
    
    # score avg
    score=0
    for i in range(len(sim_dict)):
        score+=float(sim_dict[i]['answer'])
    with open(f'{savepath}/score_avg.txt', 'w') as f:
        f.write('score avg:'+str(score/len(sim_dict)))
    print("score avg:", score/len(sim_dict))

if __name__ == "__main__":
    main()






