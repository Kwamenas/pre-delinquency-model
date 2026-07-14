from src.logger.log import logging
from src.exception.except_config import CustomException
import numpy as np
from pathlib import Path

def save_numpy(file_path:str|Path, array:np.array):
    try:
        dir_path=Path(file_path).parent
        dir_path.mkdir(parents=True,exist_ok=True)

        with open(file_path,"wb")as fileobj:
            np.save(fileobj,array)
    except Exception as e:
        raise CustomException(e)

def load_numpy(file_path:str|Path):
    try:
        with open(file_path,"rb") as fileobj:
            return np.load(fileobj)
    except Exception as e:
        raise CustomException (e)
