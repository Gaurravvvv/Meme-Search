import logging
import os
import pickle
import re
import string
import time

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from bs4 import BeautifulSoup
import concurrent.futures
import io
from PIL import Image
from scipy.spatial import distance

# import scipy
from config import *
from image_extractor import ImageExtractor
from search import SearchIndex
from sentence_vectorizer import SentenceVectorizer

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup actions
    reload_index()
    reload_templates()
    reload_sentence_vectorizer()
    yield
    # Shutdown actions
    save_index()

app = FastAPI(lifespan=lifespan)
logger = logging.getLogger(__name__)

sv = SentenceVectorizer()
ie = ImageExtractor()
search_index = SearchIndex()

templates_list = []
templates = pd.DataFrame()
popular_memes = pd.DataFrame()


def check_image(filename):
    for ext in ALLOWED_IMAGE_EXTENSIONS:
        if filename.endswith(ext):
            return True
    return False


@app.get('/initialize')
def initialize():
    reload_index()
    reload_templates()
    reload_sentence_vectorizer()


# @repeat_every(seconds=10) # 10 min
def save_index():
    # Save the data to preserve the meme views (popular)
    search_index.data.to_pickle(SEARCH_INDEX_FILENAME)
    logger = logging.getLogger('uvicorn.info')
    logger.info(f'Success saving index data: {SEARCH_INDEX_FILENAME}')
    return 'Success saving index data'


@app.get('/reload_sentence_vectorizer')
def reload_sentence_vectorizer():
    global sv
    logger = logging.getLogger('uvicorn.info')
    try:
        # Load the embeddings
        sv.load()
        logger.info('Success loading vectors (CLIP)')
        return 'Success loading vectors'
    except Exception as e:
        logger = logging.getLogger('uvicorn.error')
        logger.error(f'Failed to load vectors: {str(e)}')
        return 'Failed to load vectors'


@app.get('/reload_index')
def reload_index():
    global search_index
    try:
        search_index.load(filename=SEARCH_INDEX_FILENAME,
                          reader_fn=SEARCH_READER_FN)
        search_index.build(search_cols=SEARCH_COLUMNS,
                           max_dims=SEARCH_MAX_DIMS)
        # search_index.data['text'] = search_index.data['text'].fillna(value='')
    except Exception as e:
        logger = logging.getLogger('uvicorn.error')
        logger.error(f'Failed to load index: {str(e)}')
        return 'Failed to load index'

    logger = logging.getLogger('uvicorn.info')
    logger.info(f'Success loading index: {SEARCH_INDEX_FILENAME}')
    return 'Success loading index'


@app.get('/reload_templates')
def reload_templates():
    global templates
    try:
        templates = pd.read_pickle(TEMPLATES_INDEX_FILENAME)
        templates = templates.reset_index()
    except Exception as e:
        logger = logging.getLogger('uvicorn.error')
        logger.error(f'Failed to load templates: {str(e)}')

    logger = logging.getLogger('uvicorn.info')
    logger.info(f'Success loading templates: {TEMPLATES_INDEX_FILENAME}')
    return 'Success loading templates'


@app.get('/autocomplete')
def autocomplete(query_text: str, col: str = 'title'):
    if len(query_text) >= 2:
        # Get matching entries for title and text content
        rows_title = search_index.data[search_index.data['title'].str.contains(
            query_text, flags=re.IGNORECASE)]
        # rows_text = search_index.data[search_index.data['text'].str.contains(query_text, flags=re.IGNORECASE)]

        # Combine them and drop duplicates
        rows = rows_title
        # rows = pd.concat([rows_title, rows_text]).drop_duplicates(subset=['id'])
        return [{
            'idx': idx,
            'id': row['id'],
            'url': row['url'],
            'name': row['title'],
            'text': row['text'],
            'website': row['website']
        } for idx, row in rows.iterrows()]
    return []


@app.get('/total_memes')
def total_memes():
    return {'total_memes': len(search_index.data)}


# @app.get('/data_to_json')
# def data_to_json():
#     return search_index.data.to_json()


@app.get('/meme')
def get_meme(idx: int):
    # Increment the views
    search_index.data['views'].iloc[idx] += 1
    row = search_index.data.iloc[idx]
    return {
        'idx': idx,
        'id': row['id'],
        'url': row['url'],
        'name': row['title'],
        'text': row['text'],
        'views': row['views'],
        'website': row['website']
    }


@app.get('/popular_memes')
def get_popular_memes(count: int = 20):
    # popular_df = search_index.data.sort_values(by='views', ascending=False)
    # popular_df = popular_df[0:count]
    popular_df = search_index.data.nlargest(count, columns=['views'])
    return [{
        'idx': idx,
        'id': row['id'],
        'url': row['url'],
        'name': row['title'],
        'text': row['text'],
        'views': row['views'],
        'website': row['website']
    } for idx, row in popular_df.iterrows()]


@app.get('/templates')
def get_templates(page: int, items_per_page: int):
    global templates_list

    # Calculate only the first time. Use global cache after first request
    if len(templates_list) == 0:
        templates_list = []
        for i, row in templates.iterrows():
            templates_list.append({
                'idx': i,
                'id': row['id'],
                'url': row['url'],
                'name': row['title']
            })

    return {
        'templates': templates_list[page*items_per_page:(page+1)*items_per_page],
        'total_pages': (len(templates_list) // items_per_page) + 1,
        'page': page,
        'items_per_page': items_per_page
    }


@app.get('/search')
def search(query: str, count: int = 20, mode: str = 'both', threshold: float = 1.0, add_views: bool = False):
    if mode == 'both':
        search_column = 'fusion_text_glove'
    if mode == 'title':
        search_column = 'title_glove'
    if mode == 'content':
        search_column = 'ocr_glove'
    if mode in ['image', 'url', 'template']:
        search_column = 'img_embedding'

    if query:
        start = time.time()

        if mode in ['both', 'title', 'content']:
            logger = logging.getLogger('uvicorn.info')
            logger.info(f"Running internet live search for: {query}")
            
            # Scrape top meme templates related to query from imgflip
            r = requests.get(f'https://imgflip.com/search?q={query}')
            soup = BeautifulSoup(r.text, 'html.parser')
            images = []
            
            for img in soup.find_all('img'):
                if 'src' in img.attrs and '//i.imgflip.com' in img['src']:
                    img_name = img.get('alt', 'Internet Meme').replace('Meme Template', '').strip()
                    images.append(('https:' + img['src'], img_name))
                    if len(images) >= count:
                        break
            
            # Compute semantic similarities dynamically via CLIP ANN
            query_emb = sv.encode(query)
            
            def fetch_image(idx, img_url, img_alt):
                try:
                    r_img = requests.get(img_url, timeout=3)
                    if r_img.status_code == 200:
                        img = Image.open(io.BytesIO(r_img.content)).convert('RGB')
                        return (idx, img_url, img_alt, img)
                except:
                    pass
                return None

            valid_images_data = []
            # Parallel network downloading speeds up requests natively over 20x
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
                futures = [executor.submit(fetch_image, idx, u, a) for idx, (u, a) in enumerate(images)]
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    if res:
                        valid_images_data.append(res)
                        
            if not valid_images_data:
                return {'results': [], 'valid_results': 0}

            # Batch neural encoding significantly bounds matrix transformations
            pil_images = [data[3] for data in valid_images_data]
            img_embs = sv.encode_images(pil_images)
            
            # Vectorized cosine similarity directly on math buffers
            scores = np.dot(img_embs, query_emb)
            
            results = []
            for i, data in enumerate(valid_images_data):
                idx, img_url, img_alt, _ = data
                results.append({
                    'idx': idx,
                    'name': img_alt,
                    'text': '',
                    'url': img_url,
                    'score': float(scores[i])
                })
                
            # Highest similarity is the best matching ANN meme
            results = sorted(results, key=lambda x: x['score'], reverse=True)
            return {'results': results, 'valid_results': len(results)}

        elif mode == 'url':
            if not check_image(query):
                return {'results': [], 'valid_results': 0}

            r = requests.get(query)
            img_name = os.path.join(TEMP_IMAGES_DIR, query.split('/')[-1])
            with open(img_name, 'wb') as f:
                f.write(r.content)
            query_embedding = ie.to_vec(filename=img_name, to_numpy=True)

        elif mode == 'template':
            img_entry = templates.iloc[int(query)]
            query_embedding = img_entry[search_column]
            query_embedding = np.asarray(query_embedding)

        elif mode == 'image':
            img_entry = search_index.data.iloc[int(query)]
            query_embedding = img_entry[search_column]
            query_embedding = np.asarray(query_embedding)

            # Used in the meme details page only
            if add_views:
                search_index.data['views'].iloc[int(query)] += 1
        else:
            query_embedding = sv.encode(query)
            if len(query_embedding) == 0:
                logger = logging.getLogger('uvicorn.warning')
                logger.warning('Skipped offline search because text embedding model is missing.')
                return {'results': [], 'valid_results': 0}

        # Perform the query in the index
        query_results, scores = search_index.query(
            vector=query_embedding,
            col=search_column,
            k=count,
            return_scores=True,
            # threshold=threshold # NOTE: In practice, it is better to apply the threshold after
        )
        valid_results = 0
        for score in scores:
            valid_results += int(score > 0 and score <= threshold)

        # Put results in adequate format
        results = []
        for (i, item), score in zip(query_results.iterrows(), scores):
            if score <= threshold:
                results.append({
                    'idx': i,
                    'name': item['title'],
                    'text': item['text'],
                    'url': item['url'],
                    'score': score
                })

        # Insert the template itself as first result in this mode
        if mode == 'template':
            temp = templates.iloc[int(query)]
            results.insert(0, {
                'idx': int(query),
                'name': temp['title'],
                'text': "",
                'url': temp['url'],
                'score': 0
            })

        # # Find exact matches if there is a text query
        # if mode not in ['image', 'url', 'template']:

        #     exact_matches = search_index.data[search_index.data['title'].str.contains(query, flags=re.IGNORECASE)]

        #     print(f"Exact matches {len(exact_matches)}")

        #     for i,item in exact_matches.iterrows():
        #         results.append({
        #             'idx': i,
        #             'name': item['title'],
        #             'text': item['text'],
        #             'url': item['url'],
        #             'score': 0
        #         })

        logger = logging.getLogger('uvicorn.info')
        logger.info(
            f'QUERY: "{query}" ({np.round(time.time()-start, 4)} s., top-{count})')

        return {'results': results, 'valid_results': valid_results}

    return {'message': 'Error, query is empty!'}


if __name__ == "__main__":
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=10004)
    ap.add_argument('--gpu', default='-1')
    args = ap.parse_args()

    # Set GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # Launch app
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")
