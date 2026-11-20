/* EXPERIMENTAL non-advertised 16 kHz mode. SET_CUR/GET_CUR responses and acoustic clock validation must be examined; never call supported from return code alone. */
/* Scoped native USB transport experiment. No resets, mixer writes or kernel
 * changes. Uses the installed libusb USBFS ISO_ASAP backend, bypassing ALSA.
 * Audio interfaces on exactly two specified Jieli devices are detached only
 * during this process and reattached on normal exit / SIGINT / SIGTERM.
 * Inputs: unsigned bus/address and raw 48k stereo S16_LE, at most 10 seconds.
 * Run ONLY after permission for this scoped driver detach and access is given.
 */
#define _POSIX_C_SOURCE 200809L
#include "libusb.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PACKETS 8
#define BYTES 64
#define QUEUE 8
typedef struct devstate {
    libusb_device_handle *h; unsigned bus,addr; int detached[2],claimed;
    unsigned char *audio; size_t length,pos; unsigned completed,packet_errors,transfer_errors;
    struct libusb_transfer *transfers[QUEUE]; int pending[QUEUE];
} devstate;
static devstate ds[2]; static volatile sig_atomic_t stop_requested;
static void stop_handler(int sig){(void)sig;stop_requested=1;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int submit(struct libusb_transfer *t) {
    devstate *d=t->user_data; size_t remain=d->length-d->pos, n=remain<PACKETS*BYTES?remain:PACKETS*BYTES;
    if(!n||stop_requested)return 0;
    memset(t->buffer,0,PACKETS*BYTES);memcpy(t->buffer,d->audio+d->pos,n);d->pos+=n;
    int r=libusb_submit_transfer(t);if(r){fprintf(stderr,"submit %u:%u: %s\n",d->bus,d->addr,libusb_error_name(r));stop_requested=1;return r;}
    for(int i=0;i<QUEUE;i++)if(d->transfers[i]==t)d->pending[i]=1;
    return 0;
}
static void LIBUSB_CALL complete(struct libusb_transfer *t){
    devstate *d=t->user_data;for(int i=0;i<QUEUE;i++)if(d->transfers[i]==t)d->pending[i]=0;
    if(t->status!=LIBUSB_TRANSFER_COMPLETED){
        if(t->status!=LIBUSB_TRANSFER_CANCELLED)d->transfer_errors++;
        stop_requested=1;return;
    }
    for(int i=0;i<t->num_iso_packets;i++)if(t->iso_packet_desc[i].status!=LIBUSB_TRANSFER_COMPLETED)d->packet_errors++;
    d->completed++;submit(t);
}
static int active(void){int n=0;for(int k=0;k<2;k++)for(int i=0;i<QUEUE;i++)n+=ds[k].pending[i];return n;}
static void restore(void){
    for(int k=0;k<2;k++){
        devstate *d=&ds[k];if(!d->h)continue;
        if(d->claimed){int a=libusb_set_interface_alt_setting(d->h,1,0);int b=libusb_release_interface(d->h,1);fprintf(stderr,"restore alt0=%d release=%d bus=%u address=%u\n",a,b,d->bus,d->addr);}
        for(int i=0;i<2;i++)if(d->detached[i]&&libusb_kernel_driver_active(d->h,i)!=1){int r=libusb_attach_kernel_driver(d->h,i);fprintf(stderr,"reattach interface %d: %s bus=%u address=%u\n",i,libusb_error_name(r),d->bus,d->addr);}
        for(int i=0;i<QUEUE;i++)if(d->transfers[i]){free(d->transfers[i]->buffer);libusb_free_transfer(d->transfers[i]);}
        libusb_close(d->h);d->h=NULL;free(d->audio);
    }
}
static int configure(devstate *d,libusb_device *dev,const char *file){
    struct libusb_device_descriptor desc;if(libusb_get_device_descriptor(dev,&desc)<0||desc.idVendor!=0x4c4a||desc.idProduct!=0x4155)return -1;
    if(libusb_get_device_speed(dev)!=LIBUSB_SPEED_FULL)return -2;
    /* Exact descriptor gate: only the previously measured native endpoint. */
    struct libusb_config_descriptor *cfg=NULL;int ok=0;
    if(libusb_get_active_config_descriptor(dev,&cfg)<0)return -3;
    for(int i=0;i<cfg->bNumInterfaces;i++)for(int j=0;j<cfg->interface[i].num_altsetting;j++){
        const struct libusb_interface_descriptor *a=&cfg->interface[i].altsetting[j];
        if(a->bInterfaceNumber==1&&a->bAlternateSetting==1&&a->bNumEndpoints==1){const struct libusb_endpoint_descriptor *e=a->endpoint;ok=e->bEndpointAddress==3&&e->bmAttributes==9&&e->wMaxPacketSize==196&&e->bInterval==1;}
    }
    libusb_free_config_descriptor(cfg);if(!ok)return -4;
    FILE *f=fopen(file,"rb");if(!f)return -5;fseek(f,0,SEEK_END);long length=ftell(f);rewind(f);
    if(length<BYTES*1000*3||length>192000*10||length%BYTES){fclose(f);return -6;}
    d->length=(size_t)length;d->audio=malloc(d->length);if(!d->audio){fclose(f);return -7;}
    if(fread(d->audio,1,d->length,f)!=d->length){fclose(f);return -8;}fclose(f);
    int r=libusb_open(dev,&d->h);if(r)return r;
    for(int i=0;i<2;i++){
        int a=libusb_kernel_driver_active(d->h,i);
        if(a==1){r=libusb_detach_kernel_driver(d->h,i);if(r)return r;d->detached[i]=1;}
    }
    r=libusb_claim_interface(d->h,1);if(r)return r;d->claimed=1;
    r=libusb_set_interface_alt_setting(d->h,1,1);if(r)return r;
    unsigned char rate[3]={0x80,0x3e,0};
    r=libusb_control_transfer(d->h,0x22,0x01,0x0100,0x0003,rate,3,1000);if(r!=3)return -9; unsigned char actual[3]={0}; r=libusb_control_transfer(d->h,0xa2,0x81,0x0100,0x0003,actual,3,1000); fprintf(stderr,"GET_CUR rate=%u result=%d\n",actual[0]+(actual[1]<<8)+(actual[2]<<16),r); /* GET_CUR may be unimplemented; acoustic rate validation is mandatory. */
    fprintf(stderr,"configured %u:%u monotonic=%.9f experimental=16000/stereo/S16_LE endpoint=3\n",d->bus,d->addr,now());
    return 0;
}
int main(int argc,char **argv){
    int reverse_submit=argc==9&&!strcmp(argv[8],"--reverse-submit");
    if((argc!=8&&!reverse_submit)||strcmp(argv[1],"--approved-scoped-detach")){
        fprintf(stderr,"Usage: %s --approved-scoped-detach BUS ADDR RAW BUS ADDR RAW [--reverse-submit]\n",argv[0]);return 2;
    }
    signal(SIGINT,stop_handler);signal(SIGTERM,stop_handler);libusb_context *ctx=NULL;
    if(libusb_init(&ctx)<0)return 3;
    libusb_device **list;ssize_t n=libusb_get_device_list(ctx,&list);int result=0;
    if(n<0){libusb_exit(ctx);return 3;}
    for(int k=0;k<2;k++){
        devstate *d=&ds[k];d->bus=(unsigned)strtoul(argv[2+k*3],NULL,10);d->addr=(unsigned)strtoul(argv[3+k*3],NULL,10);
        if(k==1&&d->bus==ds[0].bus&&d->addr==ds[0].addr){result=4;break;}
        libusb_device *found=NULL;for(ssize_t j=0;j<n;j++)if(libusb_get_bus_number(list[j])==d->bus&&libusb_get_device_address(list[j])==d->addr)found=list[j];
        if(!found){result=5;break;}int r=configure(d,found,argv[4+k*3]);if(r){fprintf(stderr,"configure failed code=%d (%s)\n",r,libusb_error_name(r));result=6;break;}
    }
    libusb_free_device_list(list,1);
    if(!result)for(int order=0;order<2;order++)for(int i=0;i<QUEUE;i++){
        int k=reverse_submit?1-order:order;
        devstate *d=&ds[k];struct libusb_transfer *t=libusb_alloc_transfer(PACKETS);if(!t){result=7;stop_requested=1;break;}
        d->transfers[i]=t;unsigned char *buf=calloc(PACKETS,BYTES);if(!buf){result=7;stop_requested=1;break;}
        libusb_fill_iso_transfer(t,d->h,3,buf,PACKETS*BYTES,PACKETS,complete,d,1000);libusb_set_iso_packet_lengths(t,BYTES);submit(t);
    }
    double start=now();fprintf(stderr,"submitted monotonic=%.9f reverse_submit=%d\n",start,reverse_submit);int cancelling=0;
    while(active()){
        if(now()-start>15)stop_requested=1;
        if(stop_requested&&!cancelling){cancelling=1;for(int k=0;k<2;k++)for(int i=0;i<QUEUE;i++)if(ds[k].pending[i])libusb_cancel_transfer(ds[k].transfers[i]);}
        struct timeval tv={0,100000};int r=libusb_handle_events_timeout(ctx,&tv);if(r<0&&r!=LIBUSB_ERROR_INTERRUPTED){result=8;stop_requested=1;}
    }
    for(int k=0;k<2;k++)printf("bus=%u address=%u submitted_bytes=%zu completed_urbs=%u transfer_errors=%u iso_packet_errors=%u\n",ds[k].bus,ds[k].addr,ds[k].pos,ds[k].completed,ds[k].transfer_errors,ds[k].packet_errors);
    if(stop_requested)result=9;
    restore();libusb_exit(ctx);return result;
}
