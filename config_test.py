# CNN test configuration file 

##### DO NOT EDIT THESE LINES #####
config = {}
###################################

#### START EDITING FROM HERE ######
config['parentdir'] = r'C:\Salam\AMOS\ACCESS\word\Datasets\single_window/'                                                        # main directory
config['ONN'] = False                                                                     # set to 'True' if you are using ONN
config['batch_size'] = 16                                                                # batch size, Change to fit hardware
config['in_channels'] = 3                                                                # 1 for gray scale x-rays, and 3 for RGB (3channel) x-rays
config['out_channels'] = 16                                                               # number of classes (Use 1 for binary, Use total number of classes with background for multiclass)
config['palette'] = [0,0,0, 0,0,1, 0,0,2, 0,0,3, 0,0,4, 0,0,5, 0,0,6, 0,0,7, 0,0,8, 0,0,9, 0,0,10, 0,0,11, 0,0,12, 0,0,13, 0,0,14, 0,0,15]
config['disregard_background'] = True                                                    # For Multi-Class Only : Whether to Disregard Background (0 Class) in metric calculation
config['calculate_loss_on_bg']  = False                                                  # For Multi-Class Only : Whether to calculate loss on background class
config['input_mean'] = [0.1415, 0.1415, 0.1415]
config['input_std'] =  [0.2474, 0.2474, 0.2474]
config['num_folds'] = 1                                                                  # number of folds
config['class_weights'] = None                                                           # class weights for multi class masks, default: none
config['lossType'] = '0.5 * SMP_DiceLoss + 0.5 * SMP_JaccardLoss'                                                          # loss function: 'CrossEntropy' for multi-class. 'BCELoss' or 'DiceLoss' for binary class
config['Resize_h'] = 256                                                                 # network input size
config['Resize_w'] = config['Resize_h']
# config['load_model'] = '/content/drive/Shareddrives/Rusab/Coronary_Angiogram/Results/MixTrain_densenet121*SelfONN_ResUnet/MixTrain_densenet121*SelfONN_ResUnet_fold_3.pt'        # specify full path of pretrained model pt file
config['load_model'] = False                                                             # specify path of pretrained model wieghts or set to False to train from scratch
config['Test_Mask'] = True                                                               # set to true if you have the test masks, to compute Evaluation metricies over test set
config['model_name'] = 'densenet121_MSPCUNetPlusPlus'            # choose a unique name for result folder
config['decoder_attention'] = 'scse'                                                   #decoder attention type
config['seg_threshold'] = 0.5                                                           # Segmentation Threshold (Default 0.5)
config['new_name'] = 'densenet121_MSPCUNetPlusPlus_single_window'                                                                 #specify a new folder name to save test results,
config['fold_to_run'] = [1,1] # define as [] to loop through all folds, or specify start and end folds i.e. [3, 5] or [5, 5]     # else set to False to overwrite test results genertaed by train code
##################

##################
config['generated_masks']  = "C:/Salam/AMOS/ACCESS/" + 'Generated_mask/External/'        # path to save generated_masks for test set
config['Results_path'] = "C:/Salam/AMOS/ACCESS/" + "Results"                      # main results file
if config['new_name']:
    config['save_path'] = config['Results_path'] +'/External/'+ config['new_name']                                      # new save path
else:
    config['save_path'] = config['Results_path'] +'/'+ config['model_name']                                    # same save path used for training
##################
