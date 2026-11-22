addpath('/home/yereum/proj/multi-speaker/own/baseline/vendor/cacgmm_refinement/local/matlab');
sens={'fixture'};
win_len=90;
shit=45;
out_rtt_dir = '/home/yereum/proj/multi-speaker/own/baseline/results/logs/spatial_streaming_parity/nine_slots/';
expand=0.02;
conb=0.1;
    
if (~exist(out_rtt_dir))
    mkdir(out_rtt_dir)
end
out_rtt_file = strcat(out_rtt_dir, 'rttm_fix');
fid=fopen(out_rtt_file,'w');

for sen_i = 1:length(sens)
    fprintf('[%d/%d]\n', sen_i,length(sens) );
    sen = sens{sen_i};
    cgmm_mask_all = [];
    Pars.Fs = 16000;
    Pars.Shift = 256;
    Pars.NFFT = 400; 
    Inscp1 = strcat(out_rtt_dir, sen, '.scp');
    Ntotle = get_line_num(Inscp1);
    strtemp1 = get_strs_all(Inscp1,Ntotle);
    frame_num = floor(win_len*16000/256);
    frame_shit = floor(shit*16000/256)+1;
    iVAD = {};
    iVAD_re = {};
    VAD = {};
    VAD_re = {};
    VAD_all = {};
    for jj = 1:9
        iVAD{jj} = VAD_Ini(Pars);
        iVAD_re{jj} = VAD_Ini(Pars);
    end
    for j = 1:Ntotle
        cgmm_path = strtemp1{j};
        if j == 1
            load(cgmm_path);
            spkn = size(cgmm_mask, 1)-1;
            cgmm_mask1 = cgmm_mask;
            temp = squeeze(cgmm_mask1(1,2:end,1)-cgmm_mask1(1,1:end-1,1));
            index = find(temp==0);
            cgmm_mask1(:,index,:) = 0;
            cgmm_mask_forvad = cgmm_mask1(:,1:frame_shit,:);
            cgmm_mask_temp = cgmm_mask1(:,frame_shit+1:end-2,:);
        elseif j == Ntotle
            load(cgmm_path);
            cgmm_mask1 = cgmm_mask;
            temp = squeeze(cgmm_mask1(1,2:end,1)-cgmm_mask1(1,1:end-1,1));
            index = find(temp==0);
            cgmm_mask1(:,index,:) = 0;
            cgmm_mask_forvad = cgmm_mask1;
        else
            load(cgmm_path);
            cgmm_mask1 = cgmm_mask;
            temp = squeeze(cgmm_mask1(1,2:end,1)-cgmm_mask1(1,1:end-1,1));
            index = find(temp==0);
            cgmm_mask1(:,index,:) = 0;
            cgmm_mask_forvad = (cgmm_mask_temp + cgmm_mask1(:,1:frame_shit,:))/2;
            cgmm_mask_temp = cgmm_mask1(:,frame_shit+1:end-2,:);
        end
        cgmm_mask2=cgmm_mask_forvad(:,:,1:200);
        for num_spk = 1:spkn
            cgmm_temp = squeeze(cgmm_mask2(num_spk,:,:))';
            [iVAD{num_spk}, VAD{num_spk}] = use_VAD_detect(iVAD{num_spk}, cgmm_temp);
            [iVAD_re{num_spk}, VAD_re{num_spk}] = use_VAD_detect_re(iVAD_re{num_spk}, cgmm_temp);
            VAD{num_spk} = VAD{num_spk} | VAD_re{num_spk};
            if j ==1
                VAD_all{num_spk} = VAD{num_spk};
            else
                VAD_all{num_spk} = [VAD_all{num_spk}, VAD{num_spk}];
            end
        end
    end
    save('-mat7-binary','/home/yereum/proj/multi-speaker/own/baseline/results/logs/spatial_streaming_parity/nine_slots/activity.mat','VAD_all');
    for num_spk = 1:spkn
        VAD_all_temp = VAD_all{num_spk}';
        vad_point = vad2point(VAD_all_temp, expand, conb);
        for i = 1:length(vad_point)/2
            if vad_point(2*(i))-vad_point(2*(i)-1)<0
                continue
            else
                results = [vad_point(2*(i)-1), vad_point(2*(i))-vad_point(2*(i)-1)];
                fprintf(fid,'SPEAKER %s 1 %0.2f %0.2f <NA> <NA> %d <NA> <NA>\n',sen, results, num_spk-1);
            end
        end
    end
end
fclose(fid);
quit()
