import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,out_ch,3,padding=1,bias=False),
            nn.BatchNorm2d(out_ch),nn.ReLU(inplace=True),
            nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False),
            nn.BatchNorm2d(out_ch),nn.ReLU(inplace=True))
    def forward(self,x): return self.block(x)

class SplicingDetector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        self.features=backbone.features
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
            nn.Linear(1280,256),nn.ReLU(inplace=True),nn.Dropout(.35),nn.Linear(256,1))
        self.up1=ConvBlock(1280+192,256)
        self.up2=ConvBlock(256+80,160)
        self.up3=ConvBlock(160+40,96)
        self.up4=ConvBlock(96+24,64)
        self.up5=ConvBlock(64+16,32)
        self.final=nn.Sequential(nn.Conv2d(32,16,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(16,1,1))
    def forward(self,x):
        f=[]; z=x
        for i,layer in enumerate(self.features):
            z=layer(z)
            if i in [1,2,3,4,6,8]: f.append(z)
        f1,f2,f3,f4,f6,f8=f
        cls=self.classifier(f8)
        z=F.interpolate(f8,size=f6.shape[-2:],mode="bilinear",align_corners=False)
        z=self.up1(torch.cat([z,f6],1))
        z=F.interpolate(z,size=f4.shape[-2:],mode="bilinear",align_corners=False)
        z=self.up2(torch.cat([z,f4],1))
        z=F.interpolate(z,size=f3.shape[-2:],mode="bilinear",align_corners=False)
        z=self.up3(torch.cat([z,f3],1))
        z=F.interpolate(z,size=f2.shape[-2:],mode="bilinear",align_corners=False)
        z=self.up4(torch.cat([z,f2],1))
        z=F.interpolate(z,size=f1.shape[-2:],mode="bilinear",align_corners=False)
        z=self.up5(torch.cat([z,f1],1))
        z=F.interpolate(z,size=x.shape[-2:],mode="bilinear",align_corners=False)
        return cls,self.final(z)
