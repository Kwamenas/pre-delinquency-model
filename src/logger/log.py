import logging
import os
from datetime import datetime

time_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_dir=os.path.join(os.getcwd(),"logs",time_stamp)
os.makedirs(log_dir,exist_ok=True)

log_file=f"{time_stamp}.log"
log_file_path=os.path.join(log_dir,log_file)

logging.basicConfig(
    filename=log_file_path,
    format="[ %(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
    )
