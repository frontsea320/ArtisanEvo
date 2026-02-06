import argparse
import os

import torch

from tqdm import tqdm, trange


import json
from tqdm.auto import tqdm
import sys
import spacy

from BLIP.train_vqa_func import VQA_main

def Create_annotation_for_BLIP(image_folder, outpath, dataset_db, np_num=8):
    nlp = spacy.load("en_core_web_sm")

    annotations = []
    file_names = os.listdir(image_folder)
    # Filter out non-image files and 'checkpoints'
    file_names = [f for f in file_names if f.endswith(('.png', '.jpg', '.jpeg')) and '_' in f]
    file_names.sort(key=lambda x: int(x.split("_")[-1].split('.')[0]))#sort

    cnt=0

    #output annotation.json
    for file_name in file_names:
        
        # Lookup prompt from dataset
        fname_prompt = file_name.split('_')[0]
        full_prompt = dataset_db.get(fname_prompt)
        if not full_prompt:
             for k in dataset_db:
                 if k.strip().lower() == fname_prompt.strip().lower():
                     full_prompt = k 
                     break
        if not full_prompt:
            # print(f"Warning: Prompt not found in dataset: {fname_prompt}")
            full_prompt = fname_prompt
        
        prompt_text = fname_prompt
        if fname_prompt in dataset_db:
             prompt_text = fname_prompt
        else:
             for k in dataset_db:
                 if k.strip().lower() == fname_prompt.strip().lower():
                     prompt_text = k
                     break
        
        doc = nlp(prompt_text)
        noun_phrases = []
        for chunk in doc.noun_chunks:
            if chunk.text not in ['top', 'the side', 'the left', 'the right']: 
                noun_phrases.append(chunk.text)

        # Generate entries for ALL np_indices
        for i in range(np_num):
            image_dict={}
            image_dict['image'] = image_folder+file_name
            # Unique Question ID: image_index * np_nums + np_index
            image_dict['question_id'] = cnt * np_num + i

            if(len(noun_phrases)>i):
                q_tmp = noun_phrases[i]
                image_dict['question']=f'{q_tmp}?'
            else:
                image_dict['question'] = ''
            
            image_dict['dataset']="color"
            annotations.append(image_dict)
        
        cnt+=1

    print('Number of Processed Images:', cnt)
    print('Total VQA Questions:', len(annotations))

    json_file = json.dumps(annotations)
    with open(f'{outpath}/vqa_test.json', 'w') as f:
        f.write(json_file)

def parse_args():
    parser = argparse.ArgumentParser(description="BLIP vqa evaluation.")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        required=True,
        help="Path to output BLIP vqa score",
    )
    parser.add_argument(
        "--dataset_file",
        type=str,
        default=None,
        required=True,
        help="Path to dataset JSON",
    )
    parser.add_argument(
        "--np_num",
        type=int,
        default=8,
        help="Noun phrase number, can be greater or equal to the actual noun phrase number",
    )
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    np_index = args.np_num #how many noun phrases

    # Load dataset
    with open(args.dataset_file, 'r') as f:
        dataset_db = json.load(f)

    answer = []
    # Make sure samples dir exists
    samples_dir = os.path.join(args.out_dir,"samples")
    if not os.path.exists(samples_dir):
        print(f"Samples directory not found: {samples_dir}")
        return

    sample_num = len(os.listdir(samples_dir))
    reward = torch.zeros((sample_num, np_index)).to(device='cuda')

    out_dir = args.out_dir

    order="_blip" #rename file
    
    # [OPTIMIZATION] Run VQA once for all NPs
    print(f"Generating combined VQA annotations for {np_index} noun phrases...")
    os.makedirs(f"{out_dir}/annotation_combined{order}", exist_ok=True)
    os.makedirs(f"{out_dir}/annotation_combined{order}/VQA/", exist_ok=True)
    
    Create_annotation_for_BLIP(
        f"{out_dir}/samples/",
        f"{out_dir}/annotation_combined{order}",
        dataset_db,
        np_num=np_index
    )

    print("Running batch VQA inference (this may take a moment)...")
    try:
        # VQA_main returns list of dicts: [{"question_id": id, "answer": score}, ...]
        answer_list = VQA_main(f"{out_dir}/annotation_combined{order}/",
                               f"{out_dir}/annotation_combined{order}/VQA/")
    except Exception as e:
        print(f"VQA Inference Failed: {e}")
        return

    # Process results into reward matrix
    print("Processing results...")
    # Convert list to dict for fast lookup
    result_map = {item['question_id']: float(item['answer']) for item in answer_list}

    # Load the annotation file again to see which questions were empty
    with open(f"{out_dir}/annotation_combined{order}/vqa_test.json", "r") as file:
         questions_ref = json.load(file)
    
    # Iterate over all possible (sample, np_idx) pairs to fill reward matrix
    # Format of questions_ref is flat list. order corresponds to loop in Create_annotation
    
    for item in questions_ref:
        qid = item['question_id']
        sample_idx = qid // np_index
        np_idx = qid % np_index
        
        # Check bounds
        if sample_idx < sample_num and np_idx < np_index:
            if item['question'] == '':
                 reward[sample_idx][np_idx] = 1.0
            else:
                 reward[sample_idx][np_idx] = result_map.get(qid, 0.0) # Defalut to 0 if missing (shouldn't happen)

    # Calculate Final Score (Product of first column? No, logic was:)
    # reward_final = reward[:,0]
    # for i in range(1,np_index): reward_final *= reward[:,i]
    # Actually the logic seems to be product of all NPs scores?
    # Original code:
    # reward_final = reward[:,0]
    # for i in range(1,np_index): reward_final *= reward[:,i]
    
    reward_final = reward[:, 0].clone()
    for i in range(1, np_index):
        reward_final *= reward[:, i]

    # Save final compatible format: same structure as original vqa_result.json
    # Original structure: List of dicts [{"question_id": 0, "answer": score}, ...] where question_id is IMAGE ID.
    
    final_results = []
    reward_after = 0
    for k in range(sample_num):
        score = reward_final[k].item()
        final_results.append({
            "question_id": k,
            "answer": '{:.4f}'.format(score)
        })
        reward_after += score

    os.makedirs(f"{out_dir}/annotation{order}", exist_ok=True)
    with open(f"{out_dir}/annotation{order}/vqa_result.json", "w") as file:
        json.dump(final_results, file)

    avg_score = reward_after / sample_num if sample_num > 0 else 0
    print("BLIP-VQA score:", avg_score, '!\n')
    with open(f"{out_dir}/annotation{order}/blip_vqa_score.txt", "w") as file:
        file.write("BLIP-VQA score:"+str(avg_score))



if __name__ == "__main__":
    main()
