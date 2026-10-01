import numpy as np
import random

def get_prompt_templates():
    prompt_templates = [
        '{}.',
        'a photo of a {}.',
        'a bad photo of a {}.',
        'a photo of many {}.',
        'a sculpture of a {}.',
        'a photo of the hard to see {}.',
        'a low resolution photo of the {}.',
        'a rendering of a {}.',
        'graffiti of a {}.',
        'a bad photo of the {}.',
        'a cropped photo of the {}.',
        'a tattoo of a {}.',
        'the embroidered {}.',
        'a photo of a hard to see {}.',
        'a bright photo of a {}.',
        'a photo of a clean {}.',
        'a photo of a dirty {}.',
        'a dark photo of the {}.',
        'a drawing of a {}.',
        'a photo of my {}.',
        'the plastic {}.',
        'a photo of the cool {}.',
        'a close-up photo of a {}.',
        'a black and white photo of the {}.',
        'a painting of the {}.',
        'a painting of a {}.',
        'a pixelated photo of the {}.',
        'a sculpture of the {}.',
        'a bright photo of the {}.',
        'a cropped photo of a {}.',
        'a plastic {}.',
        'a photo of the dirty {}.',
        'a jpeg corrupted photo of a {}.',
        'a blurry photo of the {}.',
        'a photo of the {}.',
        'a good photo of the {}.',
        'a rendering of the {}.',
        'a {} in a video game.',
        'a photo of one {}.',
        'a doodle of a {}.',
        'a close-up photo of the {}.',
        'the origami {}.',
        'the {} in a video game.',
        'a sketch of a {}.',
        'a doodle of the {}.',
        'a origami {}.',
        'a low resolution photo of a {}.',
        'the toy {}.',
        'a rendition of the {}.',
        'a photo of the clean {}.',
        'a photo of a large {}.',
        'a rendition of a {}.',
        'a photo of a nice {}.',
        'a photo of a weird {}.',
        'a blurry photo of a {}.',
        'a cartoon {}.',
        'art of a {}.',
        'a sketch of the {}.',
        'a embroidered {}.',
        'a pixelated photo of a {}.',
        'itap of the {}.',
        'a jpeg corrupted photo of the {}.',
        'a good photo of a {}.',
        'a plushie {}.',
        'a photo of the nice {}.',
        'a photo of the small {}.',
        'a photo of the weird {}.',
        'the cartoon {}.',
        'art of the {}.',
        'a drawing of the {}.',
        'a photo of the large {}.',
        'a black and white photo of a {}.',
        'the plushie {}.',
        'a dark photo of a {}.',
        'itap of a {}.',
        'graffiti of the {}.',
        'a toy {}.',
        'itap of my {}.',
        'a photo of a cool {}.',
        'a photo of a small {}.',
        'a tattoo of the {}.',
    ]
    return prompt_templates


def get_prompt_templates_thyroid(include_postfix=False):
    prompt_templates = [
        '{}.',
        'a photo of a {}.',
        'a ultrasound photo of a {}.',
        'a ultrasound scan of a {}.',
        'a cropped ultrasound photo of the {}.',
        'a photo of a hard to see {}.',
        'a photo of my {}.',
        'a close-up ultrasound photo of a {}.',
        'a black and white photo of the {}.',
        'a cropped photo of a {}.',
        'a photo of the {}.',
        'a photo of one {}.',
        'a close-up photo of the {}.',
        'a low resolution photo of a {}.',
        'a photo of the clean {}.',
        'a rendition of a {}.',
        'a pixelated ultrasound photo of a {}.',
        'a photo of the large {}.',
        'a black and white photo of a {}.',
        'a dark photo of a {}.',
        'an ultrasound image showing a {}.',
        'a scan revealing a {}.',
        'a medical ultrasound of a {}.',
        'a thyroid ultrasound showing a {}.',
        'a diagnostic image of a {}.',
        'a clear ultrasound scan of {}.',
        'a medical image showing a {}.',
        'an ultrasound revealing a {}.',
        'a high-resolution scan of a {}.',
        'a detailed ultrasound of a {}.',
        'a medical scan showing a {}.',
        'a diagnostic ultrasound of a {}.',
        'a thyroid scan revealing a {}.',
        'an ultrasound image of a {}.',
        'a medical scan of a {}.',
        'a medical ultrasound of a {}.',
        'a scan of a {}.',
        'a medical scan of a {}.',
        'a sonographic image of a {}.',
        'an echogenic ultrasound of a {}.',
        'a clinical ultrasound examination showing a {}.',
        'a grayscale ultrasound image of a {}.',
        'a diagnostic sonogram of a {}.',
        'a medical imaging study revealing a {}.',
        'an ultrasound examination of a {}.',
        'a sonographic scan depicting a {}.',
        'a real-time ultrasound image of a {}.',
        'a B-mode ultrasound showing a {}.',
        'a clinical scan image of a {}.',
        'an ultrasound visualization of a {}.',
        'a medical sonography image of a {}.',
        'a diagnostic imaging scan of a {}.',
        'an ultrasound examination revealing a {}.',
        'a high-quality medical ultrasound of a {}.',
        'a sonographic evaluation showing a {}.',
        'a clinical diagnostic image of a {}.',
        'an ultrasound study depicting a {}.',
        'a medical imaging scan of a {}.',
    ]   
    if include_postfix:
        prompt_templates = [p.replace('.', '') + " " + "thyroid tumor." for p in prompt_templates]
    return prompt_templates

def get_postfix_thyroid():
    postfix = [
        'thyroid tumor',
        'tumor',
        'nodule',
        'mass',
        'thyroid nodule',
        'thyroid mass',
    ]
    return postfix


def get_prompt_templates_polyp(include_postfix=False):
    prompt_templates = [
        '{}',
        'a colonoscopy photo of a {}.',
        'a colonoscopy image of a {}.',
        'a colonoscopy view of a {}.',
        'a colored colonoscopy image of the {}.',
        'a photo of a {}.',
        'a photo of the {}.',
        'a close-up colonoscopy photo of a {}.',
        'a cropped colonoscopy photo of the {}.',
        'a medical colonoscopy image of a {}.',
        'an endoscopic image showing a {}.',
        'a colonoscopy showing a {}.',
        'a diagnostic colonoscopy image of {}.',
        'a high-resolution colonoscopy of a {}.',
        'a clear colonoscopy image of {}.',
        'a medical image of a {}.',
        'a colonoscopy image revealing a {}.',
        'a bright colonoscopy photo of a {}.',
        'a colonoscopy of a {}.',
        'a dark colonoscopy image of a {}.',
        'an endoscopic view of the {}.',
        'a gastrointestinal endoscopy of a {}.',
        'a colonoscopy image of the {}.',
        'a colonoscopic view of a {}.',
        'an internal medicine image of a {}.',
        'a colorectal colonoscopy showing {}.',
        'a {} detected in colonoscopy.',
        'a {}.',
        'a lesion in the {}.',
    ]
    if include_postfix:
        prompt_templates = [p.replace('.', '') + " " + "colorectal polyp." for p in prompt_templates]
    
    return prompt_templates


def get_postfix_polyp():
    postfix = [
        'polyp',
        'adenoma',
        'colonic polyp',
        'colorectal polyp',
        'polyp'
    ]
    return postfix


def prompt_engineering_polyp(classnames, topk=1, suffix='.', is_eval=False):
    prompt_templates = get_prompt_templates_polyp()
    if is_eval:
        prompt_templates = prompt_templates[:1]
    temp_idx = np.random.randint(min(len(prompt_templates), topk))

    # if isinstance(classnames, list):
    #     classname = random.choice(classnames) if not is_eval else classnames[0]
    # else:
    assert isinstance(classnames, str), "classnames must be a valid string" 
    classname = classnames
    postfices = get_postfix_polyp()
    postfix = random.choice(postfices) if not is_eval else postfices[0]
    classname = classname + ' ' + postfix
    classname = classname.strip()

    return prompt_templates[temp_idx].replace('.', suffix).format(classname.replace(',', '').replace('+', ' '))

def prompt_engineering(classnames, topk=1, suffix='.'):
    prompt_templates = get_prompt_templates()
    temp_idx = np.random.randint(min(len(prompt_templates), topk))

    if isinstance(classnames, list):
        classname = random.choice(classnames)
    else:
        classname = classnames

    return prompt_templates[temp_idx].replace('.', suffix).format(classname.replace(',', '').replace('+', ' '))

def prompt_engineering_thyroid(classnames, topk=1, suffix='.', is_eval=False):
    prompt_templates = get_prompt_templates_thyroid()
    if is_eval:
        prompt_templates = prompt_templates[:1] # only use the first template for evaluation for deterministic results
    temp_idx = np.random.randint(min(len(prompt_templates), topk))

    if isinstance(classnames, list):
        classname = random.choice(classnames) if not is_eval else classnames[0]
    else:
        classname = classnames
    postfices = get_postfix_thyroid()
    postfix = random.choice(postfices) if not is_eval else postfices[0]
    classname = classname + ' ' + postfix
    classname = classname.strip()
    # if is_eval, prompt = "class_name + thyroid tumor."

    return prompt_templates[temp_idx].replace('.', suffix).format(classname.replace(',', '').replace('+', ' '))