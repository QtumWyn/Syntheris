	.text
	.file	"fused_softmax_cross_entropy!"
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function julia_fused_softmax_cross_entropy!_7404
.LCPI0_0:
	.long	0x3f800000                      # float 1
.LCPI0_1:
	.long	0xbf800000                      # float -1
	.section	.ltext,"axl",@progbits
	.globl	"julia_fused_softmax_cross_entropy!_7404"
	.p2align	4, 0x90
	.type	"julia_fused_softmax_cross_entropy!_7404",@function
"julia_fused_softmax_cross_entropy!_7404": # @"julia_fused_softmax_cross_entropy!_7404"
; Function Signature: fused_softmax_cross_entropy!(Array{Float32, 2}, Array{Float32, 2}, Array{Int32, 1})
# %bb.0:                                # %top
	#DEBUG_VALUE: fused_softmax_cross_entropy!:gradient_buffer <- [$rdi+0]
	#DEBUG_VALUE: fused_softmax_cross_entropy!:logits <- [$rsi+0]
	#DEBUG_VALUE: fused_softmax_cross_entropy!:targets <- [$rdx+0]
	push	rbp
	mov	rbp, rsp
	push	r15
	push	r14
	push	r13
	push	r12
	push	rbx
	sub	rsp, 184
	vxorps	xmm0, xmm0, xmm0
	vmovaps	xmmword ptr [rbp - 80], xmm0
	mov	qword ptr [rbp - 64], 0
	#APP
	mov	rax, qword ptr fs:[0]
	#NO_APP
	mov	r12, qword ptr [rax - 8]
	mov	qword ptr [rbp - 80], 4
	mov	rax, qword ptr [r12]
	mov	qword ptr [rbp - 72], rax
	lea	rax, [rbp - 80]
	mov	qword ptr [r12], rax
	mov	r9, qword ptr [rsi + 16]
	test	r9, r9
	jle	.LBB0_53
# %bb.1:                                # %L6
	mov	r8, qword ptr [rsi + 24]
	test	r8, r8
	jle	.LBB0_52
# %bb.2:                                # %L9
	cmp	qword ptr [rdi + 16], r9
	jne	.LBB0_51
# %bb.3:                                # %L9
	cmp	qword ptr [rdi + 24], r8
	jne	.LBB0_51
# %bb.4:                                # %L28
	cmp	qword ptr [rdx + 16], r8
	jne	.LBB0_50
# %bb.5:                                # %L68
	mov	rax, qword ptr [rdx]
	movsxd	rcx, dword ptr [rax]
	test	rcx, rcx
	js	.LBB0_11
# %bb.6:                                # %L68
	cmp	r9, rcx
	jle	.LBB0_11
# %bb.7:                                # %L81.lr.ph
	mov	ecx, 1
	.p2align	4, 0x90
.LBB0_8:                                # %L81
                                        # =>This Inner Loop Header: Depth=1
	cmp	r8, rcx
	je	.LBB0_12
# %bb.9:                                # %L110
                                        #   in Loop: Header=BB0_8 Depth=1
	movsxd	r10, dword ptr [rax + 4*rcx]
	test	r10, r10
	js	.LBB0_11
# %bb.10:                               # %L110
                                        #   in Loop: Header=BB0_8 Depth=1
	inc	rcx
	cmp	r9, r10
	jg	.LBB0_8
.LBB0_11:                               # %L918
	movabs	rdi, offset ".Ljl_global#7418.jit"
	movabs	rax, offset j_ArgumentError_7407
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rdi, qword ptr [r12 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 133558502852816
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_12:                               # %L122
	mov	qword ptr [rbp - 96], r12       # 8-byte Spill
	mov	rax, r8
	imul	rax, r9
	test	rax, rax
	je	.LBB0_19
# %bb.13:                               # %L155
	mov	rcx, qword ptr [rdi + 8]
	mov	rcx, qword ptr [rcx + 8]
	mov	r10, qword ptr [rsi + 8]
	cmp	rcx, qword ptr [r10 + 8]
	je	.LBB0_54
# %bb.14:                               # %L199
	mov	rcx, qword ptr [rsi]
	vmovss	xmm0, dword ptr [rcx]           # xmm0 = mem[0],zero,zero,zero
	vsubss	xmm0, xmm0, xmm0
	vucomiss	xmm0, xmm0
	jp	.LBB0_18
# %bb.15:                               # %L207.lr.ph
	mov	r10d, 1
	.p2align	4, 0x90
.LBB0_16:                               # %L207
                                        # =>This Inner Loop Header: Depth=1
	cmp	rax, r10
	je	.LBB0_19
# %bb.17:                               # %L242
                                        #   in Loop: Header=BB0_16 Depth=1
	vmovss	xmm0, dword ptr [rcx + 4*r10]   # xmm0 = mem[0],zero,zero,zero
	vsubss	xmm0, xmm0, xmm0
	inc	r10
	vucomiss	xmm0, xmm0
	jnp	.LBB0_16
.LBB0_18:                               # %L915
	movabs	rdi, offset ".Ljl_global#7417.jit"
	movabs	rax, offset j_ArgumentError_7407
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rax, qword ptr [rbp - 96]       # 8-byte Reload
	mov	rdi, qword ptr [rax + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 133558502852816
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_19:                               # %L271.preheader.split
	movabs	rax, 4611686018427387903
	cmp	r9, 2
	mov	r12d, 1
	mov	r10d, 1
	cmovge	r10, r9
	lea	rcx, [r10 - 1]
	mov	qword ptr [rbp - 160], rcx      # 8-byte Spill
	mov	r11, rcx
	and	r11, -32
	mov	r13, r9
	neg	r13
	movabs	rcx, 9223372036854775776
	and	rcx, r9
	mov	qword ptr [rbp - 168], rcx      # 8-byte Spill
	lea	rbx, [rax + 1]
	vxorps	xmm7, xmm7, xmm7
	xor	eax, eax
	mov	qword ptr [rbp - 88], rax       # 8-byte Spill
	movabs	rax, offset .LCPI0_0
	vmovss	xmm0, dword ptr [rax]           # xmm0 = mem[0],zero,zero,zero
	vmovss	dword ptr [rbp - 104], xmm0     # 4-byte Spill
	movabs	rax, offset .LCPI0_1
	vmovss	xmm0, dword ptr [rax]           # xmm0 = mem[0],zero,zero,zero
	vmovss	dword ptr [rbp - 100], xmm0     # 4-byte Spill
	mov	rax, r9
	mov	qword ptr [rbp - 176], rsi      # 8-byte Spill
	mov	qword ptr [rbp - 128], rdx      # 8-byte Spill
	mov	qword ptr [rbp - 192], r9       # 8-byte Spill
	mov	qword ptr [rbp - 184], r8       # 8-byte Spill
	mov	qword ptr [rbp - 120], r10      # 8-byte Spill
	mov	qword ptr [rbp - 112], r11      # 8-byte Spill
	mov	qword ptr [rbp - 208], r13      # 8-byte Spill
	movabs	r13, offset j_exp_7410
	jmp	.LBB0_20
	.p2align	4, 0x90
.LBB0_48:                               # %L823
                                        #   in Loop: Header=BB0_20 Depth=1
	vsubss	xmm1, xmm1, dword ptr [rbp - 224] # 16-byte Folded Reload
	vsubss	xmm0, xmm0, xmm1
	vcvtss2sd	xmm0, xmm0, xmm0
	imul	r8, qword ptr [rbp - 152]       # 8-byte Folded Reload
	add	r8, qword ptr [rbp - 144]       # 8-byte Folded Reload
	vmovss	xmm1, dword ptr [rbp - 100]     # 4-byte Reload
                                        # xmm1 = mem[0],zero,zero,zero
	vaddss	xmm1, xmm1, dword ptr [rcx + 4*r8]
	vmovsd	xmm7, qword ptr [rbp - 200]     # 8-byte Reload
                                        # xmm7 = mem[0],zero
	vaddsd	xmm7, xmm7, xmm0
	vmovss	dword ptr [rcx + 4*r8], xmm1
	lea	rcx, [r12 + 1]
	add	qword ptr [rbp - 88], 4         # 8-byte Folded Spill
	inc	rbx
	mov	r8, qword ptr [rbp - 184]       # 8-byte Reload
	cmp	r12, r8
	mov	r12, rcx
	mov	rsi, qword ptr [rbp - 176]      # 8-byte Reload
	je	.LBB0_49
.LBB0_20:                               # %L271
                                        # =>This Loop Header: Depth=1
                                        #     Child Loop BB0_23 Depth 2
                                        #     Child Loop BB0_35 Depth 2
                                        #     Child Loop BB0_40 Depth 2
                                        #     Child Loop BB0_44 Depth 2
                                        #     Child Loop BB0_47 Depth 2
	movabs	rcx, 4611686018427387903
	lea	r8, [r12 + rcx]
	mov	qword ptr [rbp - 152], r8       # 8-byte Spill
	imul	r8, rax
	mov	rcx, qword ptr [rsi]
	vmovss	xmm2, dword ptr [rcx + 4*r8]    # xmm2 = mem[0],zero,zero,zero
	cmp	r9, 1
	jne	.LBB0_21
.LBB0_39:                               # %L440
                                        #   in Loop: Header=BB0_20 Depth=1
	vmovaps	xmmword ptr [rbp - 224], xmm2   # 16-byte Spill
	vmovsd	qword ptr [rbp - 200], xmm7     # 8-byte Spill
	mov	rax, qword ptr [rdx]
	mov	qword ptr [rbp - 136], r12      # 8-byte Spill
	movsxd	rax, dword ptr [rax + 4*r12 - 4]
	mov	qword ptr [rbp - 144], rax      # 8-byte Spill
	vxorps	xmm0, xmm0, xmm0
	mov	r12d, 1
	mov	r14, rdi
	mov	r15, rsi
	.p2align	4, 0x90
.LBB0_40:                               # %L462
                                        #   Parent Loop BB0_20 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmovss	dword ptr [rbp - 48], xmm0      # 4-byte Spill
	mov	rax, qword ptr [r15 + 16]
	imul	rax, rbx
	add	rax, r12
	mov	rcx, qword ptr [r15]
	vmovss	xmm0, dword ptr [rcx + 4*rax - 4] # xmm0 = mem[0],zero,zero,zero
	vsubss	xmm0, xmm0, dword ptr [rbp - 224] # 16-byte Folded Reload
	vzeroupper
	call	r13
	mov	rax, qword ptr [r14]
	mov	rcx, qword ptr [r14 + 16]
	imul	rcx, rbx
	add	rcx, r12
	vmovss	dword ptr [rax + 4*rcx - 4], xmm0
	vmovss	xmm1, dword ptr [rbp - 48]      # 4-byte Reload
                                        # xmm1 = mem[0],zero,zero,zero
	vaddss	xmm1, xmm1, xmm0
	vmovss	dword ptr [rbp - 48], xmm1      # 4-byte Spill
	vmovss	xmm0, dword ptr [rbp - 48]      # 4-byte Reload
                                        # xmm0 = mem[0],zero,zero,zero
	mov	rax, qword ptr [rbp - 208]      # 8-byte Reload
	add	rax, r12
	inc	rax
	inc	r12
	cmp	rax, 1
	jne	.LBB0_40
# %bb.41:                               # %L663.preheader
                                        #   in Loop: Header=BB0_20 Depth=1
	movabs	rax, offset j_log_7411
	call	rax
	mov	rcx, qword ptr [r15]
	mov	rax, qword ptr [r15 + 16]
	mov	rdx, rax
	imul	rdx, qword ptr [rbp - 152]      # 8-byte Folded Reload
	add	rdx, qword ptr [rbp - 144]      # 8-byte Folded Reload
	vmovss	xmm1, dword ptr [rcx + 4*rdx]   # xmm1 = mem[0],zero,zero,zero
	vmovss	xmm2, dword ptr [rbp - 104]     # 4-byte Reload
                                        # xmm2 = mem[0],zero,zero,zero
	vdivss	xmm2, xmm2, dword ptr [rbp - 48] # 4-byte Folded Reload
	mov	rcx, qword ptr [r14]
	mov	r8, qword ptr [r14 + 16]
	mov	r9, qword ptr [rbp - 192]       # 8-byte Reload
	cmp	r9, 32
	mov	rdi, r14
	jae	.LBB0_43
# %bb.42:                               #   in Loop: Header=BB0_20 Depth=1
	xor	esi, esi
	mov	rdx, qword ptr [rbp - 128]      # 8-byte Reload
	mov	r10, qword ptr [rbp - 120]      # 8-byte Reload
	mov	r11, qword ptr [rbp - 112]      # 8-byte Reload
	mov	r12, qword ptr [rbp - 136]      # 8-byte Reload
	jmp	.LBB0_46
	.p2align	4, 0x90
.LBB0_21:                               # %L350.preheader
                                        #   in Loop: Header=BB0_20 Depth=1
	mov	r8d, 2
	cmp	r9, 33
	jl	.LBB0_34
# %bb.22:                               # %vector.ph454
                                        #   in Loop: Header=BB0_20 Depth=1
	mov	qword ptr [rbp - 48], rbx       # 8-byte Spill
	lea	r8, [r11 + 2]
	vbroadcastss	ymm1, xmm2
	mov	r14, rax
	imul	r14, qword ptr [rbp - 88]       # 8-byte Folded Reload
	lea	r15, [rcx + r14]
	add	r15, 100
	xor	r14d, r14d
	vmovaps	ymm3, ymm1
	vmovaps	ymm2, ymm1
	vmovaps	ymm0, ymm1
	.p2align	4, 0x90
.LBB0_23:                               # %vector.body459
                                        #   Parent Loop BB0_20 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmovups	ymm4, ymmword ptr [r15 + 4*r14 - 96]
	vblendvps	ymm5, ymm4, ymm1, ymm4
	vmovups	ymm6, ymmword ptr [r15 + 4*r14 - 64]
	vblendvps	ymm1, ymm1, ymm4, ymm4
	vmaxps	ymm4, ymm1, ymm5
	vcmpunordps	ymm5, ymm1, ymm1
	vblendvps	ymm1, ymm4, ymm1, ymm5
	vblendvps	ymm4, ymm6, ymm3, ymm6
	vmovups	ymm5, ymmword ptr [r15 + 4*r14 - 32]
	vblendvps	ymm3, ymm3, ymm6, ymm6
	vmaxps	ymm4, ymm3, ymm4
	vcmpunordps	ymm6, ymm3, ymm3
	vblendvps	ymm3, ymm4, ymm3, ymm6
	vblendvps	ymm4, ymm5, ymm2, ymm5
	vmovups	ymm6, ymmword ptr [r15 + 4*r14]
	vblendvps	ymm2, ymm2, ymm5, ymm5
	vmaxps	ymm4, ymm2, ymm4
	vcmpunordps	ymm5, ymm2, ymm2
	vblendvps	ymm2, ymm4, ymm2, ymm5
	vblendvps	ymm4, ymm6, ymm0, ymm6
	vblendvps	ymm0, ymm0, ymm6, ymm6
	vmaxps	ymm4, ymm0, ymm4
	vcmpunordps	ymm5, ymm0, ymm0
	vblendvps	ymm0, ymm4, ymm0, ymm5
	add	r14, 32
	cmp	r11, r14
	jne	.LBB0_23
# %bb.24:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vblendvps	ymm4, ymm1, ymm3, ymm1
	vblendvps	ymm1, ymm3, ymm1, ymm1
	vmaxps	ymm3, ymm1, ymm4
	vcmpunordps	ymm4, ymm1, ymm1
	vblendvps	ymm1, ymm3, ymm1, ymm4
	vblendvps	ymm3, ymm1, ymm2, ymm1
	vblendvps	ymm1, ymm2, ymm1, ymm1
	vmaxps	ymm2, ymm1, ymm3
	vcmpunordps	ymm3, ymm1, ymm1
	vblendvps	ymm1, ymm2, ymm1, ymm3
	vblendvps	ymm2, ymm1, ymm0, ymm1
	vblendvps	ymm0, ymm0, ymm1, ymm1
	vmaxps	ymm1, ymm0, ymm2
	vcmpunordps	ymm2, ymm0, ymm0
	vblendvps	ymm0, ymm1, ymm0, ymm2
	vextractf128	xmm1, ymm0, 1
	vblendvps	xmm2, xmm0, xmm1, xmm0
	vblendvps	xmm0, xmm1, xmm0, xmm0
	vmaxps	xmm1, xmm0, xmm2
	vcmpunordps	xmm2, xmm0, xmm0
	vblendvps	xmm0, xmm1, xmm0, xmm2
	vmovshdup	xmm1, xmm0              # xmm1 = xmm0[1,1,3,3]
	vmovd	ebx, xmm0
	test	ebx, ebx
	js	.LBB0_25
# %bb.26:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vmovaps	xmm2, xmm0
	jmp	.LBB0_27
	.p2align	4, 0x90
.LBB0_43:                               # %vector.ph
                                        #   in Loop: Header=BB0_20 Depth=1
	vbroadcastss	ymm3, xmm2
	mov	rsi, r8
	imul	rsi, qword ptr [rbp - 88]       # 8-byte Folded Reload
	add	rsi, rcx
	add	rsi, 96
	xor	r10d, r10d
	mov	r12, qword ptr [rbp - 136]      # 8-byte Reload
	mov	rdx, qword ptr [rbp - 168]      # 8-byte Reload
	.p2align	4, 0x90
.LBB0_44:                               # %vector.body
                                        #   Parent Loop BB0_20 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulps	ymm4, ymm3, ymmword ptr [rsi + 4*r10 - 96]
	vmulps	ymm5, ymm3, ymmword ptr [rsi + 4*r10 - 64]
	vmulps	ymm6, ymm3, ymmword ptr [rsi + 4*r10 - 32]
	vmulps	ymm7, ymm3, ymmword ptr [rsi + 4*r10]
	vmovups	ymmword ptr [rsi + 4*r10 - 96], ymm4
	vmovups	ymmword ptr [rsi + 4*r10 - 64], ymm5
	vmovups	ymmword ptr [rsi + 4*r10 - 32], ymm6
	vmovups	ymmword ptr [rsi + 4*r10], ymm7
	add	r10, 32
	cmp	rdx, r10
	jne	.LBB0_44
# %bb.45:                               # %middle.block
                                        #   in Loop: Header=BB0_20 Depth=1
	mov	rsi, rdx
	cmp	r9, rdx
	mov	rdx, qword ptr [rbp - 128]      # 8-byte Reload
	mov	r10, qword ptr [rbp - 120]      # 8-byte Reload
	mov	r11, qword ptr [rbp - 112]      # 8-byte Reload
	je	.LBB0_48
.LBB0_46:                               # %scalar.ph
                                        #   in Loop: Header=BB0_20 Depth=1
	mov	r15, r8
	imul	r15, qword ptr [rbp - 88]       # 8-byte Folded Reload
	add	r15, rcx
	.p2align	4, 0x90
.LBB0_47:                               # %L666
                                        #   Parent Loop BB0_20 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmulss	xmm3, xmm2, dword ptr [r15 + 4*rsi]
	vmovss	dword ptr [r15 + 4*rsi], xmm3
	inc	rsi
	cmp	r9, rsi
	jne	.LBB0_47
	jmp	.LBB0_48
.LBB0_25:                               #   in Loop: Header=BB0_20 Depth=1
	vmovaps	xmm2, xmm1
	vmovaps	xmm1, xmm0
.LBB0_27:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vmaxss	xmm2, xmm1, xmm2
	vcmpunordss	xmm3, xmm1, xmm1
	vblendvps	xmm2, xmm2, xmm1, xmm3
	vmovd	ebx, xmm2
	vshufpd	xmm1, xmm0, xmm0, 1             # xmm1 = xmm0[1,0]
	test	ebx, ebx
	js	.LBB0_28
# %bb.29:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vmovaps	xmm3, xmm2
	jmp	.LBB0_30
.LBB0_28:                               #   in Loop: Header=BB0_20 Depth=1
	vmovapd	xmm3, xmm1
	vmovaps	xmm1, xmm2
.LBB0_30:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vmaxss	xmm2, xmm1, xmm3
	vcmpunordss	xmm3, xmm1, xmm1
	vblendvps	xmm1, xmm2, xmm1, xmm3
	vmovd	ebx, xmm1
	vshufps	xmm0, xmm0, xmm0, 255           # xmm0 = xmm0[3,3,3,3]
	test	ebx, ebx
	js	.LBB0_31
# %bb.32:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vmovaps	xmm2, xmm1
	mov	rbx, qword ptr [rbp - 48]       # 8-byte Reload
	jmp	.LBB0_33
.LBB0_31:                               #   in Loop: Header=BB0_20 Depth=1
	vmovaps	xmm2, xmm0
	vmovaps	xmm0, xmm1
	mov	rbx, qword ptr [rbp - 48]       # 8-byte Reload
.LBB0_33:                               # %middle.block451
                                        #   in Loop: Header=BB0_20 Depth=1
	vmaxss	xmm1, xmm0, xmm2
	vcmpunordss	xmm2, xmm0, xmm0
	vblendvps	xmm2, xmm1, xmm0, xmm2
	cmp	qword ptr [rbp - 160], r11      # 8-byte Folded Reload
	je	.LBB0_39
.LBB0_34:                               # %scalar.ph452
                                        #   in Loop: Header=BB0_20 Depth=1
	dec	r8
	imul	rax, qword ptr [rbp - 88]       # 8-byte Folded Reload
	add	rcx, rax
	jmp	.LBB0_35
	.p2align	4, 0x90
.LBB0_37:                               # %L350
                                        #   in Loop: Header=BB0_35 Depth=2
	vmovdqa	xmm0, xmm1
.LBB0_38:                               # %L350
                                        #   in Loop: Header=BB0_35 Depth=2
	vmaxss	xmm0, xmm2, xmm0
	vcmpunordss	xmm1, xmm2, xmm2
	vblendvps	xmm2, xmm0, xmm2, xmm1
	inc	r8
	cmp	r10, r8
	je	.LBB0_39
.LBB0_35:                               # %L350
                                        #   Parent Loop BB0_20 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	vmovd	xmm1, dword ptr [rcx + 4*r8]    # xmm1 = mem[0],zero,zero,zero
	vmovd	eax, xmm1
	test	eax, eax
	jns	.LBB0_37
# %bb.36:                               #   in Loop: Header=BB0_35 Depth=2
	vmovaps	xmm0, xmm2
	vmovdqa	xmm2, xmm1
	jmp	.LBB0_38
.LBB0_49:                               # %L910
	vcvtsi2sd	xmm0, xmm8, r8
	vdivsd	xmm0, xmm7, xmm0
	mov	rax, qword ptr [rbp - 72]
	mov	rcx, qword ptr [rbp - 96]       # 8-byte Reload
	mov	qword ptr [rcx], rax
	add	rsp, 184
	pop	rbx
	pop	r12
	pop	r13
	pop	r14
	pop	r15
	pop	rbp
	vzeroupper
	ret
.LBB0_53:                               # %L930
	movabs	rdi, offset ".Ljl_global#7424.jit"
	movabs	rax, offset j_ArgumentError_7407
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rdi, qword ptr [r12 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 133558502852816
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_52:                               # %L927
	movabs	rdi, offset ".Ljl_global#7423.jit"
	movabs	rax, offset j_ArgumentError_7407
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rdi, qword ptr [r12 + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 133558502852816
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_51:                               # %L924
	movabs	rdi, offset ".Ljl_global#7422.jit"
	movabs	rax, offset j_DimensionMismatch_7419
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rdi, qword ptr [r12 + 16]
	movabs	r14, 133558502852816
	add	r14, -84173888
	movabs	rax, offset ijl_gc_small_alloc
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_50:                               # %L921
	movabs	rdi, offset ".Ljl_global#7420.jit"
	movabs	rax, offset j_DimensionMismatch_7419
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rdi, qword ptr [r12 + 16]
	movabs	r14, 133558502852816
	add	r14, -84173888
	movabs	rax, offset ijl_gc_small_alloc
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.LBB0_54:                               # %L157
	movabs	rdi, offset ".Ljl_global#7408.jit"
	movabs	rax, offset j_ArgumentError_7407
	call	rax
	mov	rbx, rax
	mov	qword ptr [rbp - 64], rax
	mov	rax, qword ptr [rbp - 96]       # 8-byte Reload
	mov	rdi, qword ptr [rax + 16]
	movabs	rax, offset ijl_gc_small_alloc
	movabs	r14, 133558502852816
	mov	esi, 360
	mov	edx, 16
	mov	rcx, r14
	call	rax
	mov	qword ptr [rax - 8], r14
	mov	qword ptr [rax], rbx
	mov	qword ptr [rbp - 64], 0
	movabs	rcx, offset ijl_throw
	mov	rdi, rax
	call	rcx
.Lfunc_end0:
	.size	"julia_fused_softmax_cross_entropy!_7404", .Lfunc_end0-"julia_fused_softmax_cross_entropy!_7404"
                                        # -- End function
	.type	".L+Core.Float64#7406",@object  # @"+Core.Float64#7406"
	.section	.lrodata,"al",@progbits
	.p2align	3, 0x0
".L+Core.Float64#7406":
	.quad	".L+Core.Float64#7406.jit"
	.size	".L+Core.Float64#7406", 8

.set ".Ljl_global#7417.jit", 133557732255328
	.size	".Ljl_global#7417.jit", 8
.set ".Ljl_global#7408.jit", 133557732255376
	.size	".Ljl_global#7408.jit", 8
.set ".Ljl_global#7418.jit", 133557732255440
	.size	".Ljl_global#7418.jit", 8
.set ".Ljl_global#7420.jit", 133557732255488
	.size	".Ljl_global#7420.jit", 8
.set ".Ljl_global#7422.jit", 133557732255552
	.size	".Ljl_global#7422.jit", 8
.set ".Ljl_global#7423.jit", 133557732255616
	.size	".Ljl_global#7423.jit", 8
.set ".Ljl_global#7424.jit", 133557732255664
	.size	".Ljl_global#7424.jit", 8
.set ".L+Main.Base.DimensionMismatch#7421.jit", 133558418678928
	.size	".L+Main.Base.DimensionMismatch#7421.jit", 8
.set ".L+Core.ArgumentError#7409.jit", 133558502852816
	.size	".L+Core.ArgumentError#7409.jit", 8
.set ".L+Core.Float64#7406.jit", 133558503428976
	.size	".L+Core.Float64#7406.jit", 8
	.section	".note.GNU-stack","",@progbits
