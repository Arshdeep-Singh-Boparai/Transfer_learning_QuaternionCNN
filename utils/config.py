sample_rate = 32000
clip_samples = sample_rate * 3  #length of audio: 10 for GTZA, 5 for RAVDESS, 3 for ESC-50, 3 for RAVDESS
mel_bins = 64
fmin = 50
fmax = 14000
window_size = 1024
hop_size = 320
window = 'hann'
pad_mode = 'reflect'
center = True
device = 'cuda'
ref = 1.0
amin = 1e-10
top_db = None


#for GTZAN
#labels = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal','pop', 'reggae', 'rock'] 
    
#for RAVDESS    
labels = ['01','02','03','04','05','06','07','08']

#for ESC-50
#labels = ['dog', 'chirpingbirds', 'vacuumcleaner', 'thunderstorm', 'doorwoodknock', 'canopening', 'crow', 'clapping', 'fireworks', 'chainsaw', 'airplane', 'mouseclick', 'pouringwater', 'train', 'sheep', 'waterdrops', 'churchbells', 'clockalarm', 'keyboardtyping', 'wind', 'footsteps', 'frog', 'cow', 'brushingteeth', 'carhorn', 'cracklingfire', 'helicopter', 'drinkingsipping', 'rain', 'insects', 'laughing', 'hen', 'engine', 'breathing', 'cryingbaby', 'handsaw', 'coughing', 'glassbreaking', 'snoring', 'toiletflush', 'pig', 'washingmachine', 'clocktick', 'sneezing', 'rooster', 'seawaves', 'siren', 'cat', 'doorwoodcreaks', 'crickets']


    
lb_to_idx = {lb: idx for idx, lb in enumerate(labels)}
idx_to_lb = {idx: lb for idx, lb in enumerate(labels)}
classes_num = len(labels)
