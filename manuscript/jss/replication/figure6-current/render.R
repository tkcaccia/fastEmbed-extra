# Figure 6. Run Rscript --vanilla render.R figure6.csv figure6.pdf
suppressPackageStartupMessages(library(grid))
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L, capabilities("cairo"))
z <- read.csv(args[1], stringsAsFactors = FALSE, check.names = FALSE)
d <- subset(z, figure_location == "scaling_curves")
u <- subset(z, figure_location == "umap_one_gpu")
u <- u[order(u$graph_build_gpus), ]
f <- subset(z, figure_location == "failure_label")
cards <- c(1L, 2L, 4L, 8L)
fields <- c("time_s", "peak_ram_gib", "peak_total_vram_gib",
            "peak_card_vram_gib")
stopifnot(all(z$operation %in% c("knn", "tsne", "umap")),
          nrow(d) == 28L, all(d$status == "pass"), nrow(u) == 4L,
          all(u$series == "cuml_supplied"), all(u$fit_gpus == 1),
          identical(u$graph_build_gpus, cards), all(u$knn_included == "no"),
          all(u$initialization == "supplied_float32"), all(u$status == "pass"),
          all(u$umap_epochs == 200), length(unique(u$start_sha256)) == 1L,
          nrow(f) == 2L, all(f$cards == 1L), all(is.na(f$time_s)),
          f$status[f$operation == "tsne"] == "cuda_capacity",
          f$status[f$operation == "umap"] == "nonfinite_layout",
          all(is.finite(as.matrix(rbind(d,u)[fields]))),
          all(as.matrix(rbind(d,u)[fields]) > 0))

W <- 676
H <- 533
cairo_pdf(args[2], width = W/72, height = H/72, bg = "white",
          family = "Liberation Sans", pointsize = 11)
grid.newpage()
pushViewport(viewport(xscale = c(0,W), yscale = c(H,0)))
ink <- "#142C3C"
muted <- "#455D6B"
axiscol <- "#78929F"
gridcol <- "#D9E3E7"
clr <- c(resident = "#005585", "file-backed" = "#00765B",
         rapids = "#943A68", cuml = "#A54204")
symbol <- c(resident = 16, "file-backed" = 17, rapids = 15, cuml = 1)
style <- c(resident = "solid", "file-backed" = "42", rapids = "62")
txt <- function(x,y,s,sz=11,col=ink,face=1,just="centre",rot=0) {
    grid.text(s,x,y,default.units="native",just=just,rot=rot,
              gp=gpar(fontsize=sz,fontface=face,col=col,lineheight=.97))
}
seg <- function(x,y,xx,yy,col=axiscol,lwd=.8,lty=1) {
    grid.segments(x,y,xx,yy,default.units="native",
                  gp=gpar(col=col,lwd=lwd,lty=lty,lineend="butt"))
}
dot <- function(x,y,g) {
    grid.points(x,y,default.units="native",pch=symbol[g],
        size=unit(if (g=="cuml") 8.7 else 8.6,"pt"),
        gp=gpar(col=clr[g],lwd=if (g=="cuml") 2 else 1.1))
}
key <- function(x,y,g,s) {
    if (g!="cuml") seg(x,y,x+20,y,clr[g],2.3,style[g])
    dot(x+10,y,g)
    txt(x+25,y,s,12.5,ink,1,"left")
}
key(7,13,"resident","fastEmbedR resident")
key(163,13,"file-backed","fastEmbedR file-backed")
key(345,13,"rapids","RAPIDS cuVS")
key(468,13,"cuml","RAPIDS cuML (supplied start)")
seg(6,28,W-6,28,"#ABBDC6")
op <- c("knn","tsne","umap")
left <- c(72,277,482)
wid <- 184
mid <- left+wid/2
top <- c(80,188,296,404)
high <- 87
ticks <- list(c(20,50,100,200,500,1000,2000), c(5,10,20,50,100,200),
              c(5,10,20,50,100),c(2,5,10,20,50,100))
labs <- c("Time (s)", "Peak RAM\n(GiB)", "Peak total\nVRAM (GiB)",
          "Peak VRAM\nper GPU (GiB)")
headings <- c("KNN","t-SNE","Fuzzy UMAP")
for(j in 1:3) txt(mid[j],43,headings[j],15.3,ink,2)
txt(mid[1],63,"faissR and RAPIDS cuVS",11.4,muted)
txt(mid[2],63,"cuML ran out of GPU memory",11.3,clr["cuml"])
txt(mid[3],63,"cuML with spectral start failed",11.3,clr["cuml"])
for(i in 1:4) {
    field <- fields[i]
    tk <- ticks[[i]]
    lim <- range(log(c(tk,d[[field]],u[[field]])))+c(-.16,.19)
    y <- function(v) top[i]+high*(lim[2]-log(v))/diff(lim)
    txt(15,top[i]+high/2,labs[i],12.6,ink,1,"centre",90)
    for(j in 1:3) {
        x0 <- left[j]
        x <- x0 + seq(25,wid-13,length.out=4)
        end <- top[i]+high
        seg(x0,y(tk),x0+wid,y(tk),gridcol,.86)
        seg(x0,top[i],x0,end)
        seg(x0,end,x0+wid,end)
        seg(x,end,x,end+3)
        if(j==1) txt(x0-6,y(tk),format(tk,trim=TRUE,big.mark=","),11,
                     muted,1,"right")
        if(i==4) txt(x,end+13,as.character(cards),12.4)
        for(g in names(style)) {
            p <- d[d$operation==op[j] & d$series==g,]
            if (!nrow(p)) next
            p <- p[order(p$cards),]
            stopifnot(identical(p$cards,cards))
            yy <- y(p[[field]])
            xpos <- x
            # Group all one-card UMAP markers above the same tick.
            if (j == 3) xpos[1] <- xpos[1] + 15
            seg(xpos[-4],yy[-4],xpos[-1],yy[-1],clr[g],2.25,style[g])
            dot(xpos,yy,g)
        }
        if (j==3) {
            # All four fits ran on ONE GPU. Offsets keep the symbols legible.
            # Each value includes loading the start, not its computation.
            yy <- y(u[[field]])
            dot(x[1]+c(-19,-11,-3,5),yy,"cuml")
            val <- if(i==1) {
                sprintf("%.1f\u2013%.1f s",min(u[[field]]),max(u[[field]]))
            } else {
                stopifnot(length(unique(round(u[[field]],2)))==1L)
                sprintf("%.2f GiB",u[[field]][1])
            }
            yytext <- if (i==1) min(yy)-13 else min(yy)-9.6
            txt(x[1]+24,yytext,paste("1 GPU", val, sep="  |  "),
                11.4,clr["cuml"],2,"left")
        }
    }
}
txt((left[1]+left[3]+wid)/2,523,"GPUs used for the timed operation",13,ink,2)
popViewport()
invisible(dev.off())
