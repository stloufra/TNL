//
// Created by stloufra on 4/13/25.
//

#ifndef DOUBLEGONIO_H
#define DOUBLEGONIO_H
#include "Double.h"

#pragma once


namespace TNL::Arithmetics {

   /* Computes sin(a) using Taylor series.
      Assumes |a| <= pi/32.                           */
   template< typename T >
   __cuda_callable__
   static Double<T> sin_taylor(const Double<T> &a) {
     const double thresh = 0.5 * std::abs(to_T(a)) * Double<T>::_eps();
     Double<T> r;
     Double<T> s;
     Double<T> t;
     Double<T> x;

     if (a.is_zero()) {
       return 0.0;
     }

     int i = 0;
     x = -sqr(a);
     s = a;
     r = a;
     do {
       r *= x;
       t = r * Double<T>( Double< T >::inv_fact[i][0],  Double< T >::inv_fact[i][1]);
       s += t;
       i += 2;
     } while (i < Double< T >::inv_fact::nInvFact && std::abs(to_T(t)) > thresh);

     return s;
   }


   template< typename T >
   __cuda_callable__
   static Double<T> cos_taylor(const Double<T> &a) {
     const double thresh = 0.5 * Double<T>::_eps();
     Double<T> r;
     Double<T> s;
     Double<T> t;
     Double<T> x;

     if (a.is_zero()) {
       return 1.0;
     }

     x = -sqr(a);
     r = x;
     s = 1.0 + mul_pwr2(r, 0.5);
     int i = 1;
     do {
       r *= x;
       t = r * Double<T>( Double< T >::inv_fact[i][0],  Double< T >::inv_fact[i][1]);
       s += t;
       i += 2;
     } while (i <  Double< T >::inv_fact::nInvFact  && std::abs(to_T(t)) > thresh);

     return s;
   }

   template< typename T >
   __cuda_callable__
   static void sincos_taylor(const Double<T> &a,
                             Double<T> &sin_a, Double<T> &cos_a) {
     if (a.is_zero()) {
       sin_a = 0.0;
       cos_a = 1.0;
       return;
     }

     sin_a = sin_taylor(a);
     cos_a = sqrt(1.0 - sqr(sin_a));
   }

    template< typename T >
      __cuda_callable__
      Double<T> sin(const Double<T> &A) {

     /* Strategy.  To compute sin(x), we choose integers a, b so that

          x = s + a * (pi/2) + b * (pi/16)

        and |s| <= pi/32.  Using the fact that

          sin(pi/16) = 0.5 * sqrt(2 - sqrt(2 + sqrt(2)))

        we can compute sin(x) from sin(s), cos(s).  This greatly
        increases the convergence of the sine Taylor series. */

     if (A.is_zero()) {
       return 0.0;
     }

     // approximately reduce modulo 2*pi
     Double<T> z = nint(A / Double<T>::_2pi);
     Double<T> r = A - Double<T>::_2pi * z;

     // approximately reduce modulo pi/2 and then modulo pi/16.
     Double<T> t;
     double q = std::floor(r[0] / Double<T>::_pi2[0] + 0.5f);
     t = r - Double<T>::_pi2 * q;
     const int j = static_cast<int>(q);
     q = std::floor(t[0] / Double<T>::_pi16[0] + 0.5f);
     t -= Double<T>::_pi16 * q;
     const int k = static_cast<int>(q);
     const int abs_k = std::abs(k);

     if (j < -2 || j > 2) {
       Double<T>::error("(Double<T>::sin): Cannot reduce modulo pi/2.");
       return Double<T>::_nan;
     }

     if (abs_k > 4) {
       Double<T>::error("(Double<T>::sin): Cannot reduce modulo pi/16.");
       return Double<T>::_nan;
     }

     if (k == 0) {
       switch (j) {
         case 0:
           return sin_taylor(t);
         case 1:
           return cos_taylor(t);
         case -1:
           return -cos_taylor(t);
         default:
           return -sin_taylor(t);
       }
     }

     Double<T> u( Double<T>::cos_table[abs_k-1][0],  Double<T>::cos_table[abs_k-1][1]);
     Double<T> v(Double<T>::sin_table[abs_k-1][0], Double<T>::sin_table[abs_k-1][1]);
     Double<T> sin_t;
     Double<T> cos_t;
     sincos_taylor(t, sin_t, cos_t);
     if (j == 0) {
       if (k > 0) {
         r = u * sin_t + v * cos_t;
       } else {
         r = u * sin_t - v * cos_t;
       }
     } else if (j == 1) {
       if (k > 0) {
         r = u * cos_t - v * sin_t;
       } else {
         r = u * cos_t + v * sin_t;
       }
     } else if (j == -1) {
       if (k > 0) {
         r = v * sin_t - u * cos_t;
       } else if (k < 0) {
         r = -u * cos_t - v * sin_t;
       }
     } else {
       if (k > 0) {
         r = -u * sin_t - v * cos_t;
       } else {
         r = v * cos_t - u * sin_t;
       }
     }

     return r;
   }


      template< typename T >
      __cuda_callable__
      Double<T> cos(const Double<T> &A) {

     if (A.is_zero()) {
       return 1.0;
     }

     // approximately reduce modulo 2*pi
     Double<T> z = nint(A / Double<T>::_2pi);
     Double<T> r = A - z * Double<T>::_2pi;

     // approximately reduce modulo pi/2 and then modulo pi/16
     Double<T> t;
     double q = std::floor(r[0] / Double<T>::_pi2[0] + 0.5);
     t = r - Double<T>::_pi2 * q;
     const int j = static_cast<int>(q);
     q = std::floor(t[0] / Double<T>::_pi16[0] + 0.5);
     t -= Double<T>::_pi16 * q;
     const int k = static_cast<int>(q);
     const int abs_k = std::abs(k);

     if (j < -2 || j > 2) {
       Double<T>::error("(Double<T>::cos): Cannot reduce modulo pi/2.");
       return Double<T>::_nan;
     }

     if (abs_k > 4) {
       Double<T>::error("(Double<T>::cos): Cannot reduce modulo pi/16.");
       return Double<T>::_nan;
     }

     if (k == 0) {
       switch (j) {
         case 0:
           return cos_taylor(t);
         case 1:
           return -sin_taylor(t);
         case -1:
           return sin_taylor(t);
         default:
           return -cos_taylor(t);
       }
     }

     Double<T> sin_t;
     Double<T> cos_t;
     sincos_taylor(t, sin_t, cos_t);
     Double<T> u(Double<T>::cos_table[abs_k-1][0], Double<T>::cos_table[abs_k-1][1]);
     Double<T> v(Double<T>::sin_table[abs_k-1][0], Double<T>::sin_table[abs_k-1][1]);

     if (j == 0) {
       if (k > 0) {
         r = u * cos_t - v * sin_t;
       } else {
         r = u * cos_t + v * sin_t;
       }
     } else if (j == 1) {
       if (k > 0) {
         r = - u * sin_t - v * cos_t;
       } else {
         r = v * cos_t - u * sin_t;
       }
     } else if (j == -1) {
       if (k > 0) {
         r = u * sin_t + v * cos_t;
       } else {
         r = u * sin_t - v * cos_t;
       }
     } else {
       if (k > 0) {
         r = v * sin_t - u * cos_t;
       } else {
         r = - u * cos_t - v * sin_t;
       }
     }

     return r;
   }

   template< typename T >
   __cuda_callable__
   Double<T>  tan(const Double<T>  &A) {
        Double<T>  s;
        Double<T>  c;
        Double<T>::sincos(A, s, c);
        return s/c;
   }


}

#endif //DOUBLEGONIO_H
