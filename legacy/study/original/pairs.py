from PIL import Image,ImageDraw,ImageFont
import numpy as np,cv2 as cv
rows="""carefully 376 185 231 34
are 662 189 471 35
a 738 189 557 34
individuals 451 225 172 75
that 589 226 303 73
a 159 262 562 73
small 252 258 665 74
faction 329 258 57 114
that 344 326 442 157
have 355 363 253 198
daughter 541 362 457 198
safe 521 395 379 240
and 601 399 469 238
unharmed 734 395 635 238
and 160 432 783 234
want 372 435 235 277
withdraw 549 537 305 403
account 330 573 586 447
and 420 608 326 522
remaining 622 607 542 521
Make 604 639 794 565
that 207 678 140 607
an 450 677 385 605
adequate-1 515 674 466 606
adequate-2 604 674 586 606
bank 496 709 366 652"""
q=Image.open('n-000.png').convert('L');p=Image.open('p.png').convert('L')
def crops():
 for l in rows.splitlines():
  w,x,y,u,v=l.split();x,y,u,v=map(int,(x,y,u,v));u=round(u/2+21);v=round(v/2+135)
  yield w,q.crop((x-17,y-17,x+17,y+13)),p.crop((u-10,v-10,u+10,v+8))
if __name__=='__main__':
 out=Image.new('L',(640,13*58),240);d=ImageDraw.Draw(out)
 for i,(w,a,b) in enumerate(crops()):
  x=i//13*320;y=i%13*58;d.text((x,y+10),str(i+1)+' '+w,fill=0)
  out.paste(a.resize((64,56)),(x+112,y));out.paste(b.resize((64,56)),(x+182,y))
 out.save('pair.png')
