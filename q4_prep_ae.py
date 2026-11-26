# q4_prep_ae.py
# Only needed if ckpt/q3_ae512.pt (the Q3(a) autoencoder with bottleneck 512) is not available.
# It retrains that single model with exactly the same code, seed, optimiser and number of epochs as
# q3_a.py, and saves it to ckpt/q3_ae512.pt so that q4_a.py / q4_b.py / q4_c.py can run.
# Hardware can change the last digits of the result, so the validation and test MSE are printed:
# compare them with the Q3(a) table (val 0.0263, test 0.0262) and state in the report that the
# Q4 representation comes from this retrained copy.

import json
import os
from cifar_utils import *
from ae_utils import *

os.makedirs("ckpt", exist_ok=True)
data = load_data()

set_seed()
ae = ConvAE(512)
hist = train_ae(ae, data["X_train"], data["X_val"], epochs=30)
torch.save(ae.state_dict(), "ckpt/q3_ae512.pt")

test_mse = mse(reconstruct(ae, data["X_test"]), data["X_test"])
print("\nretrained AE-512: val mse", round(hist["best_val_mse"], 4),
      "| best epoch", hist["best_epoch"], "| test mse", round(test_mse, 4))
with open("q4_ae512_retrain.json", "w") as f:
    json.dump({"val_mse": hist["best_val_mse"], "best_epoch": hist["best_epoch"],
               "test_mse": test_mse}, f)
